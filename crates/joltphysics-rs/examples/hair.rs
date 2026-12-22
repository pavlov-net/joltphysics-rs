//! Simulate a horizontal strand with a pinned root on Jolt's CPU compute backend.

#![expect(clippy::print_stdout, reason = "example output")]

use jolt::{CpuHair, Groom, GroomSettings, HairMaterial, World};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let world = World::new();
    let strand = std::array::from_fn::<_, 12, _>(|i| [0.04 * i as f32, 0.0, 0.0]);
    let short = [[0.0, 1.0, 0.0], [0.05, 1.0, 0.0], [0.1, 1.0, 0.0]];
    let settings = GroomSettings {
        materials: vec![HairMaterial {
            bend_compliance: 1.0e-4,
            simulated_fraction: 1.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut hair = CpuHair::new(Groom::new(&[&strand[..], &short[..]], &settings)?)?;
    for _ in 0..12 {
        hair.step(&world, 1.0 / 60.0)?;
    }
    let positions = hair.positions().expect("took a step");
    assert_eq!(positions[strand.len()], short[0]);
    assert!(positions.last().unwrap()[1] < short[0][1]);
    let (root, tip) = (positions[0][1], positions[strand.len() - 1][1]);
    assert_eq!(root, 0.0);
    assert!(tip.is_finite() && tip < root);
    println!("Pinned root at {root:.3} m, tip at {tip:.3} m");
    Ok(())
}
