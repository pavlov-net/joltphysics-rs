//! Simulate a horizontal strand with a pinned root on Jolt's CPU compute backend.

#![expect(clippy::print_stdout, reason = "example output")]

use jolt::{CpuHair, World};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let world = World::new();
    let strand = std::array::from_fn::<_, 12, _>(|i| [0.04 * i as f32, 0.0, 0.0]);
    let short = [[0.0, 1.0, 0.0], [0.05, 1.0, 0.0], [0.1, 1.0, 0.0]];
    let mut hair = CpuHair::new(&[&strand, &short], 1.0e-4)?;
    for _ in 0..12 {
        hair.step(&world, 1.0 / 60.0)?;
    }
    let (root, tip) = hair
        .with_positions(|p| {
            assert_eq!(p[strand.len()], short[0]);
            assert!(p.last().unwrap()[1] < short[0][1]);
            (p[0][1], p[strand.len() - 1][1])
        })
        .unwrap();
    assert_eq!(root, 0.0);
    assert!(tip.is_finite() && tip < root);
    println!("Pinned root at {root:.3} m, tip at {tip:.3} m");
    Ok(())
}
