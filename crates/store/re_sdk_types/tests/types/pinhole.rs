use re_sdk_types::archetypes::Pinhole;
use re_sdk_types::{Archetype as _, AsComponents as _, ComponentBatch as _, components};

#[test]
fn roundtrip_with_kannala_brandt() {
    let kannala_brandt = [-0.02, -0.3, 0.8, -0.8];

    let expected = Pinhole {
        image_from_camera: components::PinholeProjection::from_focal_length_and_principal_point(
            [800.0, 800.0],
            [485.0, 147.0],
        )
        .serialized(Pinhole::descriptor_image_from_camera()),
        resolution: components::Resolution::from([962.0, 288.0])
            .serialized(Pinhole::descriptor_resolution()),
        kannala_brandt: components::KannalaBrandtCoefficients::from(kannala_brandt)
            .serialized(Pinhole::descriptor_kannala_brandt()),
        ..Default::default()
    };

    let arch = Pinhole::from_focal_length_and_resolution([800.0, 800.0], [962.0, 288.0])
        .with_principal_point([485.0, 147.0])
        .with_kannala_brandt(kannala_brandt);
    similar_asserts::assert_eq!(expected, arch);

    let deserialized = Pinhole::from_arrow(arch.to_arrow().unwrap()).unwrap();
    similar_asserts::assert_eq!(expected, deserialized);
}

#[test]
fn kannala_brandt_is_absent_by_default() {
    let arch = Pinhole::from_focal_length_and_resolution([800.0, 800.0], [962.0, 288.0]);
    assert!(arch.kannala_brandt.is_none());

    let deserialized = Pinhole::from_arrow(arch.to_arrow().unwrap()).unwrap();
    assert!(deserialized.kannala_brandt.is_none());
}
