//! A view of the graphics pipeline ([MS-RDPEGFX]) for forwarding a session elsewhere, such as
//! a WebRTC relay: the raw AVC420 stream as the server sent it, and where other codecs changed
//! a surface, so those areas can be sent some other way.
//!
//! [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/

use core::fmt;
use std::collections::HashMap;
use std::sync::Arc;

use ironrdp_egfx::client::{BitmapUpdate, CodecCapabilities, GraphicsPipelineHandler, Surface, default_capabilities};
use ironrdp_egfx::pdu::{
    Avc420BitmapStream, CacheImportReplyPdu, CacheToSurfacePdu, CapabilitySet, Codec1Type, EvictCacheEntryPdu,
    SolidFillPdu, SurfaceToCachePdu, SurfaceToSurfacePdu,
};
use ironrdp_pdu::geometry::ExclusiveRectangle;

/// What the graphics pipeline did, in surface coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphicsTapEvent {
    /// The negotiated capability set; `avc420` says whether H.264 frames can come at all.
    CapabilitiesConfirmed {
        avc420: bool,
    },
    /// The output was reset to this size; surfaces and streams start over.
    ResetGraphics {
        width: u32,
        height: u32,
    },
    SurfaceCreated {
        surface_id: u16,
        width: u16,
        height: u16,
    },
    SurfaceDeleted {
        surface_id: u16,
    },
    /// The surface is shown with its top-left corner at this output position.
    SurfaceMapped {
        surface_id: u16,
        x: u32,
        y: u32,
    },
    /// One AVC420 update: the H.264 access unit (Annex B) and the areas it updates.
    Avc420 {
        surface_id: u16,
        regions: Vec<ExclusiveRectangle>,
        data: Vec<u8>,
    },
    /// Pixels changed by anything other than AVC420.
    Painted {
        surface_id: u16,
        area: ExclusiveRectangle,
    },
    FrameComplete {
        frame_id: u32,
    },
}

/// Receives [`GraphicsTapEvent`]s on the session's thread; must return quickly.
#[derive(Clone)]
pub struct GraphicsTap(Arc<dyn Fn(GraphicsTapEvent) + Send + Sync>);

impl GraphicsTap {
    pub fn new(sink: impl Fn(GraphicsTapEvent) + Send + Sync + 'static) -> Self {
        Self(Arc::new(sink))
    }

    fn send(&self, event: GraphicsTapEvent) {
        (self.0)(event)
    }
}

impl fmt::Debug for GraphicsTap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GraphicsTap")
    }
}

/// The capability sets to advertise; without AVC444 only V8.1 offers H.264, since every
/// later version implies AVC444 whenever AVC is enabled.
pub(crate) fn advertised_capabilities(avc444: bool) -> Vec<CapabilitySet> {
    default_capabilities()
        .into_iter()
        .filter(|cap| avc444 || !CodecCapabilities::from_capability_set(cap).avc444)
        .collect()
}

/// The session's graphics pipeline handler: advertises the configured codecs and feeds the tap.
pub(crate) struct TapHandler {
    tap: Option<GraphicsTap>,
    avc444: bool,
    /// Size of each cached tile, to know what a cache-to-surface paints.
    cache_sizes: HashMap<u16, (u16, u16)>,
    surface_sizes: HashMap<u16, (u16, u16)>,
}

impl TapHandler {
    pub(crate) fn new(tap: Option<GraphicsTap>, avc444: bool) -> Self {
        Self {
            tap,
            avc444,
            cache_sizes: HashMap::new(),
            surface_sizes: HashMap::new(),
        }
    }

    fn send(&self, event: GraphicsTapEvent) {
        if let Some(tap) = &self.tap {
            tap.send(event);
        }
    }

    fn painted(&self, surface_id: u16, area: ExclusiveRectangle) {
        if area.right > area.left && area.bottom > area.top {
            self.send(GraphicsTapEvent::Painted { surface_id, area });
        }
    }

    /// The whole surface, for changes of unknown extent.
    fn whole_surface(&self, surface_id: u16) -> ExclusiveRectangle {
        let (right, bottom) = self
            .surface_sizes
            .get(&surface_id)
            .copied()
            .unwrap_or((u16::MAX, u16::MAX));
        ExclusiveRectangle {
            left: 0,
            top: 0,
            right,
            bottom,
        }
    }
}

fn moved(area: &ExclusiveRectangle, x: u16, y: u16) -> ExclusiveRectangle {
    ExclusiveRectangle {
        left: x,
        top: y,
        right: x.saturating_add(area.right.saturating_sub(area.left)),
        bottom: y.saturating_add(area.bottom.saturating_sub(area.top)),
    }
}

impl GraphicsPipelineHandler for TapHandler {
    fn capabilities(&self) -> Vec<CapabilitySet> {
        advertised_capabilities(self.avc444)
    }

    fn on_capabilities_confirmed(&mut self, caps: &CapabilitySet) {
        let avc420 = CodecCapabilities::from_capability_set(caps).avc420;
        self.send(GraphicsTapEvent::CapabilitiesConfirmed { avc420 });
    }

    fn on_reset_graphics(&mut self, width: u32, height: u32) {
        self.send(GraphicsTapEvent::ResetGraphics { width, height });
    }

    fn on_surface_created(&mut self, surface: &Surface) {
        self.surface_sizes.insert(surface.id, (surface.width, surface.height));
        self.send(GraphicsTapEvent::SurfaceCreated {
            surface_id: surface.id,
            width: surface.width,
            height: surface.height,
        });
    }

    fn on_surface_deleted(&mut self, surface_id: u16) {
        self.surface_sizes.remove(&surface_id);
        self.send(GraphicsTapEvent::SurfaceDeleted { surface_id });
    }

    fn on_surface_mapped(&mut self, surface_id: u16, origin_x: u32, origin_y: u32) {
        self.send(GraphicsTapEvent::SurfaceMapped {
            surface_id,
            x: origin_x,
            y: origin_y,
        });
    }

    fn on_avc420(&mut self, surface_id: u16, stream: &Avc420BitmapStream<'_>) {
        if self.tap.is_some() {
            self.send(GraphicsTapEvent::Avc420 {
                surface_id,
                regions: stream.rectangles.clone(),
                data: stream.data.to_vec(),
            });
        }
    }

    fn on_bitmap_updated(&mut self, update: &BitmapUpdate) {
        if update.codec_id != Codec1Type::Avc420 {
            self.painted(update.surface_id, update.destination_rectangle.clone());
        }
    }

    fn on_solid_fill(&mut self, pdu: &SolidFillPdu) {
        for area in &pdu.rectangles {
            self.painted(pdu.surface_id, area.clone());
        }
    }

    fn on_surface_to_surface(&mut self, pdu: &SurfaceToSurfacePdu) {
        for point in &pdu.destination_points {
            self.painted(
                pdu.destination_surface_id,
                moved(&pdu.source_rectangle, point.x, point.y),
            );
        }
    }

    fn on_surface_to_cache(&mut self, pdu: &SurfaceToCachePdu) {
        let area = &pdu.source_rectangle;
        let size = (
            area.right.saturating_sub(area.left),
            area.bottom.saturating_sub(area.top),
        );
        self.cache_sizes.insert(pdu.cache_slot, size);
    }

    fn on_cache_to_surface(&mut self, pdu: &CacheToSurfacePdu) {
        for point in &pdu.destination_points {
            let area = match self.cache_sizes.get(&pdu.cache_slot) {
                Some(&(width, height)) => moved(
                    &ExclusiveRectangle {
                        left: 0,
                        top: 0,
                        right: width,
                        bottom: height,
                    },
                    point.x,
                    point.y,
                ),
                // Imported from the persistent cache: size unknown here.
                None => self.whole_surface(pdu.surface_id),
            };
            self.painted(pdu.surface_id, area);
        }
    }

    fn on_evict_cache_entry(&mut self, pdu: &EvictCacheEntryPdu) {
        self.cache_sizes.remove(&pdu.cache_slot);
    }

    fn on_cache_import_reply(&mut self, pdu: &CacheImportReplyPdu) {
        for slot in &pdu.cache_slots {
            self.cache_sizes.remove(slot);
        }
    }

    fn on_frame_complete(&mut self, frame_id: u32) {
        self.send(GraphicsTapEvent::FrameComplete { frame_id });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use ironrdp_egfx::pdu::{Color, Point};

    use super::*;

    fn rect(left: u16, top: u16, right: u16, bottom: u16) -> ExclusiveRectangle {
        ExclusiveRectangle {
            left,
            top,
            right,
            bottom,
        }
    }

    fn recording_handler() -> (TapHandler, Arc<Mutex<Vec<GraphicsTapEvent>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let tap = GraphicsTap::new(move |event| sink.lock().expect("events lock").push(event));
        (TapHandler::new(Some(tap), false), events)
    }

    #[test]
    fn without_avc444_only_v8_1_offers_h264() {
        let caps = advertised_capabilities(false);
        assert!(
            caps.iter()
                .all(|cap| !CodecCapabilities::from_capability_set(cap).avc444)
        );
        assert!(
            caps.iter()
                .any(|cap| CodecCapabilities::from_capability_set(cap).avc420)
        );
        assert_eq!(advertised_capabilities(true), default_capabilities());
    }

    #[test]
    fn other_codecs_report_the_areas_they_paint() {
        let (mut handler, events) = recording_handler();
        handler.on_solid_fill(&SolidFillPdu {
            surface_id: 1,
            fill_pixel: Color {
                b: 0,
                g: 0,
                r: 0,
                xa: 0,
            },
            rectangles: vec![rect(0, 0, 8, 8), rect(4, 4, 4, 4)],
        });
        handler.on_surface_to_cache(&SurfaceToCachePdu {
            surface_id: 1,
            cache_key: 7,
            cache_slot: 2,
            source_rectangle: rect(10, 10, 26, 18),
        });
        handler.on_cache_to_surface(&CacheToSurfacePdu {
            cache_slot: 2,
            surface_id: 1,
            destination_points: vec![Point { x: 100, y: 50 }],
        });
        handler.on_surface_to_surface(&SurfaceToSurfacePdu {
            source_surface_id: 1,
            destination_surface_id: 1,
            source_rectangle: rect(0, 0, 4, 2),
            destination_points: vec![Point { x: 1, y: 1 }],
        });
        assert_eq!(
            *events.lock().expect("events lock"),
            vec![
                GraphicsTapEvent::Painted {
                    surface_id: 1,
                    area: rect(0, 0, 8, 8)
                },
                GraphicsTapEvent::Painted {
                    surface_id: 1,
                    area: rect(100, 50, 116, 58)
                },
                GraphicsTapEvent::Painted {
                    surface_id: 1,
                    area: rect(1, 1, 5, 3)
                },
            ]
        );
    }
}
