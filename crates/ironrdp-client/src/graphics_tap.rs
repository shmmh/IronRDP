//! A view of the graphics pipeline ([MS-RDPEGFX]) for forwarding a session elsewhere, such as
//! a WebRTC relay: the raw AVC420 stream as the server sent it (or the 4:2:0 main view of AVC444),
//! and where other codecs changed a surface, so those areas can be sent some other way.
//!
//! [MS-RDPEGFX]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpegfx/

use core::fmt;
use std::collections::HashMap;
use std::sync::Arc;

use ironrdp_egfx::client::{BitmapUpdate, CodecCapabilities, GraphicsPipelineHandler, Surface, default_capabilities};
use ironrdp_egfx::pdu::{
    Avc420BitmapStream, Avc444BitmapStream, CacheImportReplyPdu, CacheToSurfacePdu, CapabilitySet, Codec1Type,
    Encoding, EvictCacheEntryPdu, SolidFillPdu, SurfaceToCachePdu, SurfaceToSurfacePdu,
};
use ironrdp_pdu::geometry::ExclusiveRectangle;

/// What the graphics pipeline did, in surface coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphicsTapEvent {
    /// The negotiated capability set; `avc420` says whether H.264 frames can come at all.
    ///
    /// Sent again with `avc420: false` when the server's AVC444 stream turns out not to be
    /// forwardable (see [`GraphicsTapEvent::Avc420`]).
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
    ///
    /// AVC444 updates arrive here too, as their main (luma) view: a 4:2:0 picture of the
    /// update, without the extra chroma detail of the auxiliary view.
    Avc420 {
        surface_id: u16,
        regions: Vec<ExclusiveRectangle>,
        data: Vec<u8>,
    },
    /// Pixels changed by anything other than AVC420 or a forwarded AVC444 main view.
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
/// later version implies AVC444 whenever AVC is enabled. With a tap, AVC444 is forwarded as its
/// main view, so the V10 sets can stay.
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
    /// Whether AVC444 main views reach the tap; off once a chroma picture is a reference picture.
    forwards_avc444: bool,
    /// Size of each cached tile, to know what a cache-to-surface paints.
    cache_sizes: HashMap<u16, (u16, u16)>,
    surface_sizes: HashMap<u16, (u16, u16)>,
}

impl TapHandler {
    pub(crate) fn new(tap: Option<GraphicsTap>, avc444: bool) -> Self {
        Self {
            tap,
            avc444,
            forwards_avc444: true,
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

/// Whether an Annex B access unit holds a slice that later pictures may predict from
/// (`nal_ref_idc` above zero on a coded slice, NAL types 1 and 5).
fn has_reference_slice(data: &[u8]) -> bool {
    data.windows(4).filter(|window| window[..3] == [0, 0, 1]).any(|window| {
        let header = window[3];
        let nal_type = header & 0x1F;
        (nal_type == 1 || nal_type == 5) && header & 0x60 != 0
    })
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
        self.forwards_avc444 = true;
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

    // Luma and chroma pictures share one H.264 stream (MS-RDPEGFX 2.2.4.5). The luma pictures
    // play on their own only while no chroma picture is a reference: once one is, later luma
    // pictures may predict from it, so forwarding stops and the tap is told H.264 won't come.
    fn on_avc444(&mut self, surface_id: u16, stream: &Avc444BitmapStream<'_>) {
        if self.tap.is_none() || !self.forwards_avc444 {
            return;
        }
        let (luma, chroma) = match stream.encoding {
            Encoding::LUMA => (Some(&stream.stream1), None),
            Encoding::CHROMA => (None, Some(&stream.stream1)),
            _ => (Some(&stream.stream1), stream.stream2.as_ref()),
        };
        if let Some(luma) = luma {
            self.send(GraphicsTapEvent::Avc420 {
                surface_id,
                regions: luma.rectangles.clone(),
                data: luma.data.to_vec(),
            });
        }
        if chroma.is_some_and(|chroma| has_reference_slice(chroma.data)) {
            tracing::warn!("AVC444 chroma pictures are references; no longer forwarding the luma view");
            self.forwards_avc444 = false;
            self.send(GraphicsTapEvent::CapabilitiesConfirmed { avc420: false });
        }
    }

    fn on_bitmap_updated(&mut self, update: &BitmapUpdate) {
        let forwarded = match update.codec_id {
            Codec1Type::Avc420 => true,
            Codec1Type::Avc444 | Codec1Type::Avc444v2 => self.forwards_avc444,
            _ => false,
        };
        if !forwarded {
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

    fn recording_handler(avc444: bool) -> (TapHandler, Arc<Mutex<Vec<GraphicsTapEvent>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let tap = GraphicsTap::new(move |event| sink.lock().expect("events lock").push(event));
        (TapHandler::new(Some(tap), avc444), events)
    }

    fn sub_stream(left: u16, data: &[u8]) -> Avc420BitmapStream<'_> {
        Avc420BitmapStream {
            rectangles: vec![rect(left, 0, left + 16, 16)],
            quant_qual_vals: Vec::new(),
            data,
        }
    }

    fn forwarded(data: &[u8], left: u16) -> GraphicsTapEvent {
        GraphicsTapEvent::Avc420 {
            surface_id: 1,
            regions: vec![rect(left, 0, left + 16, 16)],
            data: data.to_vec(),
        }
    }

    // Annex B slices: a P slice nothing predicts from (nal_ref_idc 0) and a reference one.
    const NON_REFERENCE_SLICE: &[u8] = &[0, 0, 0, 1, 0x01, 0x88];
    const REFERENCE_SLICE: &[u8] = &[0, 0, 0, 1, 0x41, 0x9A];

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
    fn tap_advertises_the_v10_sets_and_expects_h264_from_them() {
        let (mut handler, events) = recording_handler(true);
        let caps = handler.capabilities();
        assert!(matches!(caps.first(), Some(CapabilitySet::V10_7 { .. })));
        handler.on_capabilities_confirmed(&caps[0]);
        assert_eq!(
            *events.lock().expect("events lock"),
            vec![GraphicsTapEvent::CapabilitiesConfirmed { avc420: true }]
        );
    }

    #[test]
    fn avc444_main_view_reaches_the_tap_and_chroma_does_not() {
        let (mut handler, events) = recording_handler(true);
        let luma = [0, 0, 0, 1, 0x65, 0x88];
        handler.on_avc444(
            1,
            &Avc444BitmapStream {
                encoding: Encoding::LUMA_AND_CHROMA,
                stream1: sub_stream(0, &luma),
                stream2: Some(sub_stream(16, NON_REFERENCE_SLICE)),
            },
        );
        handler.on_avc444(
            1,
            &Avc444BitmapStream {
                encoding: Encoding::LUMA,
                stream1: sub_stream(32, REFERENCE_SLICE),
                stream2: None,
            },
        );
        handler.on_avc444(
            1,
            &Avc444BitmapStream {
                encoding: Encoding::CHROMA,
                stream1: sub_stream(48, NON_REFERENCE_SLICE),
                stream2: None,
            },
        );
        assert_eq!(
            *events.lock().expect("events lock"),
            vec![forwarded(&luma, 0), forwarded(REFERENCE_SLICE, 32)]
        );
    }

    #[test]
    fn reference_chroma_pictures_stop_the_avc444_forwarding() {
        let (mut handler, events) = recording_handler(true);
        handler.on_avc444(
            1,
            &Avc444BitmapStream {
                encoding: Encoding::CHROMA,
                stream1: sub_stream(0, REFERENCE_SLICE),
                stream2: None,
            },
        );
        handler.on_avc444(
            1,
            &Avc444BitmapStream {
                encoding: Encoding::LUMA,
                stream1: sub_stream(0, NON_REFERENCE_SLICE),
                stream2: None,
            },
        );
        assert_eq!(
            *events.lock().expect("events lock"),
            vec![GraphicsTapEvent::CapabilitiesConfirmed { avc420: false }]
        );
    }

    #[test]
    fn other_codecs_report_the_areas_they_paint() {
        let (mut handler, events) = recording_handler(false);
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
