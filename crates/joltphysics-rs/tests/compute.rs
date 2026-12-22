//! The commands that hair gives to an application's compute device.

use jolt::{
    Access, BodySettings, BufferInfo, BufferUsage, ComputeDevice, Dispatch, Error, GpuGroom,
    GpuHair, Groom, GroomSettings, HairMaterial, HairShaders, Motion, Scalp, Shape, StepError,
    World,
};
use std::sync::Arc;

#[derive(Debug)]
struct Buffer {
    usage: BufferUsage,
    size: usize,
    data: Option<Vec<u8>>,
}

/// Creates plain data, or fails on request.
#[derive(Default)]
struct Device {
    failing: bool,
}

impl ComputeDevice for Device {
    type Shader = String;
    type Buffer = Buffer;
    type Error = &'static str;

    fn create_shader(&mut self, name: &str, group_size: [u32; 3]) -> Result<String, &'static str> {
        assert!(group_size[0] >= 32 && group_size[1..] == [1, 1]);
        if self.failing {
            return Err("no shaders");
        }
        Ok(name.to_owned())
    }

    fn create_buffer(&mut self, buffer: BufferInfo<'_>) -> Result<Buffer, &'static str> {
        assert!(buffer.size > 0 && buffer.size.is_multiple_of(buffer.stride));
        assert!(buffer.data.is_none_or(|data| data.len() == buffer.size));
        assert!(buffer.data.is_some() || buffer.usage == BufferUsage::Writable);
        if self.failing {
            return Err("no memory");
        }
        Ok(Buffer {
            usage: buffer.usage,
            size: buffer.size,
            data: buffer.data.map(<[u8]>::to_vec),
        })
    }
}

type Hair = GpuHair<String, Buffer>;

fn hair(device: &mut Device, groom: Groom) -> Hair {
    let shaders = HairShaders::new(device).unwrap();
    let groom = GpuGroom::new(device, groom).unwrap();
    GpuHair::new(device, &shaders, &groom).unwrap()
}

fn names<S: AsRef<str>, B>(dispatches: &[Dispatch<S, B>]) -> Vec<&str> {
    dispatches
        .iter()
        .map(|d| d.shader.as_ref().as_ref())
        .collect()
}

fn bound<'a>(dispatch: &'a Dispatch<String, Buffer>, name: &str) -> &'a Arc<Buffer> {
    let binding = dispatch.bindings.iter().find(|b| b.name == name);
    &binding.expect("a bound buffer").buffer
}

fn words(buffer: &Buffer) -> Vec<u32> {
    let (words, _) = buffer.data.as_ref().expect("contents").as_chunks();
    words.iter().map(|word| u32::from_ne_bytes(*word)).collect()
}

const LONG: [[f32; 3]; 4] = [[0., 0., 0.], [0.1, 0., 0.], [0.2, 0., 0.], [0.3, 0., 0.]];
const SHORT: [[f32; 3]; 2] = [[0., 0., 0.1], [0.1, 0., 0.1]];

fn groom(scalp: Option<Scalp>) -> Groom {
    Groom::new(
        &[&LONG[..], &SHORT[..]],
        &GroomSettings {
            materials: vec![HairMaterial {
                simulated_fraction: 1.,
                ..Default::default()
            }],
            scalp,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn a_step_returns_complete_dispatches_in_order() {
    let world = World::new();
    let hull = Shape::convex_hull(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    let below = BodySettings::new([0., -1., 0.], Motion::Static);
    world.add_body(&hull.unwrap(), below).unwrap();
    let device = &mut Device::default();
    let mut hair = hair(device, groom(None));
    assert_eq!(hair.positions().size, 6 * 12);

    // Two iterations.
    let dispatches = hair.step(device, &world, 2. / 360.).unwrap();
    assert_eq!(
        names(&dispatches),
        [
            "HairTeleport",
            "HairCalculateCollisionPlanes",
            "HairGridClear",
            "HairGridAccumulate",
            "HairGridNormalize",
            "HairIntegrate",
            "HairUpdateStrands",
            "HairUpdateVelocityIntegrate",
            "HairUpdateStrands",
            "HairUpdateVelocity",
            "HairCalculateRenderPositions",
        ]
    );
    let mut written: Vec<&Arc<Buffer>> = Vec::new();
    for dispatch in &dispatches {
        assert_eq!(dispatch.groups[1..], [1, 1]);
        assert!(dispatch.groups[0] > 0);
        for binding in &dispatch.bindings {
            let buffer = &binding.buffer;
            match binding.access {
                Access::Constants => assert_eq!(buffer.usage, BufferUsage::Constants),
                Access::Read => {
                    assert_ne!(buffer.usage, BufferUsage::Constants);
                    // Nothing reads a buffer without contents.
                    assert!(
                        buffer.data.is_some() || written.iter().any(|b| Arc::ptr_eq(b, buffer)),
                        "{} of {}",
                        binding.name,
                        dispatch.shader
                    );
                }
                Access::ReadWrite => {
                    assert_eq!(buffer.usage, BufferUsage::Writable);
                    written.push(buffer);
                }
            }
        }
    }
    let last = dispatches.last().unwrap();
    assert!(Arc::ptr_eq(
        bound(last, "gRenderPositions"),
        hair.positions()
    ));

    // Buffers that change are new, so that the last step can still be running.
    let next = hair.step(device, &world, 1. / 360.).unwrap();
    assert_eq!(names(&next)[1], "HairGridClear");
    let shared = |name| Arc::ptr_eq(bound(&dispatches[2], name), bound(&next[1], name));
    assert!(!shared("gContext"));
    assert!(shared("gVelocityAndDensity"));

    // Too short for an iteration.
    assert!(hair.step(device, &world, 1e-4).unwrap().is_empty());
}

#[test]
fn gaps_after_short_strands_are_fixed_copies_of_the_tip() {
    let world = World::new();
    let device = &mut Device::default();
    let mut hair = hair(device, groom(None));
    let dispatches = hair.step(device, &world, 1. / 360.).unwrap();
    // The buffers interleave both strands. The roots are fixed as well.
    let fixed = words(bound(&dispatches[2], "gVerticesFixed"));
    assert_eq!(fixed, [0b1010_0011]);
    let positions = words(bound(&dispatches[0], "gInitialPositions"));
    let tip = SHORT[1].map(f32::to_bits);
    for vertex in [3, 5, 7] {
        assert_eq!(positions[3 * vertex..][..3], tip);
    }
}

#[test]
fn hair_starts_over_after_the_device_fails() {
    let world = World::new();
    let device = &mut Device::default();
    let mut hair = hair(device, groom(None));
    hair.step(device, &world, 1. / 60.).unwrap();
    device.failing = true;
    assert!(HairShaders::new(device).is_err());
    assert!(GpuGroom::new(device, groom(None)).is_err());
    assert!(matches!(
        hair.step(device, &world, 1. / 60.),
        Err(StepError::Device("no memory"))
    ));
    device.failing = false;
    let dispatches = hair.step(device, &world, 1. / 60.).unwrap();
    assert_eq!(names(&dispatches)[0], "HairTeleport");
    assert!(matches!(
        hair.step(device, &world, f32::NAN),
        Err(StepError::Hair(Error::InvalidTimeStep))
    ));
}

#[test]
fn roots_read_the_scalp_that_the_application_skinned() {
    let world = World::new();
    let device = &mut Device::default();
    let mut identity = [0.; 16];
    for i in 0..4 {
        identity[5 * i] = 1.;
    }
    let vertices = |device: &mut Device| {
        let buffer = BufferInfo {
            usage: BufferUsage::Writable,
            size: 4 * 12,
            stride: 12,
            data: None,
        };
        Arc::new(device.create_buffer(buffer).unwrap())
    };

    let mut bald = hair(device, groom(None));
    let skinned = vertices(device);
    assert!(matches!(
        bald.set_scalp_vertices(skinned, &identity),
        Err(Error::InvalidValue)
    ));

    let scalp = Scalp {
        vertices: vec![[-1., 0., -1.], [-1., 0., 1.], [1., 0., -1.], [1., 0., 1.]],
        triangles: vec![[0, 1, 2], [2, 1, 3]],
        skin: None,
    };
    let mut hair = hair(device, groom(Some(scalp)));
    // Until then, the roots use the rest pose.
    let dispatches = hair.step(device, &world, 1. / 360.).unwrap();
    assert_eq!(names(&dispatches)[..2], ["HairTeleport", "HairSkinRoots"]);
    let rest = bound(&dispatches[1], "gScalpVertices");
    assert_eq!((rest.usage, rest.size), (BufferUsage::Static, 4 * 12));
    let triangles = words(bound(&dispatches[1], "gScalpTriangles"));
    assert_eq!(triangles, [0, 1, 2, 2, 1, 3]);

    let skinned = vertices(device);
    hair.set_scalp_vertices(Arc::clone(&skinned), &identity)
        .unwrap();
    let dispatches = hair.step(device, &world, 1. / 360.).unwrap();
    assert_eq!(names(&dispatches)[0], "HairSkinRoots");
    assert!(Arc::ptr_eq(
        bound(&dispatches[0], "gScalpVertices"),
        &skinned
    ));
    // The roots move to the new scalp during the iterations.
    assert!(names(&dispatches).contains(&"HairUpdateRoots"));
}
