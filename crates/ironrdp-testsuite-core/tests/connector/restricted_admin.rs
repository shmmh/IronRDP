use ironrdp_connector::{ClientConnector, ClientConnectorState, Credentials, Sequence as _};
use ironrdp_core::{WriteBuf, decode, encode_vec};
use ironrdp_pdu::mcs::SendDataRequest;
use ironrdp_pdu::nego;
use ironrdp_pdu::rdp::ClientInfoPdu;
use ironrdp_pdu::x224::X224;

fn connector() -> ClientConnector {
    let mut config = super::test_config();
    config.enable_credssp = true;
    config.autologon = true;
    config.credentials = Credentials::UsernamePassword {
        username: "test".into(),
        password: "secret-sentinel".into(),
    };
    ClientConnector::new(config, "127.0.0.1:3389".parse().unwrap())
}

fn confirm(flags: nego::ResponseFlags, protocol: nego::SecurityProtocol) -> Vec<u8> {
    encode_vec(&X224(nego::ConnectionConfirm::Response { flags, protocol })).unwrap()
}

#[test]
fn restricted_admin_requests_the_mode_over_credssp_only() {
    let mut connector = connector().with_restricted_admin().unwrap();
    assert!(connector.restricted_admin_enabled());
    let mut output = WriteBuf::new();
    connector.step_no_input(&mut output).unwrap();
    let request = decode::<X224<nego::ConnectionRequest>>(output.filled()).unwrap().0;
    assert_eq!(request.flags, nego::RequestFlags::RESTRICTED_ADMIN_MODE_REQUIRED);
    assert_eq!(
        request.protocol,
        nego::SecurityProtocol::HYBRID | nego::SecurityProtocol::HYBRID_EX
    );

    let response = confirm(
        nego::ResponseFlags::RESTRICTED_ADMIN_MODE_SUPPORTED,
        nego::SecurityProtocol::HYBRID_EX,
    );
    connector.step(&response, None, &mut WriteBuf::new()).unwrap();
    connector.mark_security_upgrade_as_done();
    assert!(connector.should_perform_credssp());
}

#[test]
fn restricted_admin_fails_when_the_server_does_not_confirm_it() {
    for (flags, protocol) in [
        (nego::ResponseFlags::empty(), nego::SecurityProtocol::HYBRID),
        (
            nego::ResponseFlags::RESTRICTED_ADMIN_MODE_SUPPORTED,
            nego::SecurityProtocol::SSL,
        ),
    ] {
        let mut connector = connector().with_restricted_admin().unwrap();
        connector.step_no_input(&mut WriteBuf::new()).unwrap();
        assert!(
            connector
                .step(&confirm(flags, protocol), None, &mut WriteBuf::new())
                .is_err()
        );
    }
}

#[test]
fn restricted_admin_needs_credssp_and_excludes_entra() {
    let mut config = super::test_config();
    config.enable_credssp = false;
    let no_credssp = ClientConnector::new(config, "127.0.0.1:3389".parse().unwrap());
    assert!(no_credssp.with_restricted_admin().is_err());
    assert!(connector().with_entra_auth().with_restricted_admin().is_err());
}

#[test]
fn restricted_admin_client_info_carries_no_password() {
    let mut connector = connector().with_restricted_admin().unwrap();
    connector.state = ClientConnectorState::SecureSettingsExchange {
        io_channel_id: 1003,
        user_channel_id: 1002,
    };
    let mut output = WriteBuf::new();
    connector.step_no_input(&mut output).unwrap();
    let data = decode::<X224<SendDataRequest<'_>>>(output.filled()).unwrap().0;
    let pdu = decode::<ClientInfoPdu>(&data.user_data).unwrap();
    assert_eq!(pdu.client_info.credentials.username, "test");
    assert!(pdu.client_info.credentials.password.is_empty());
}
