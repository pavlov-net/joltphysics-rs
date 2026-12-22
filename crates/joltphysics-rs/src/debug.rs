use crate::{Position, World, sys};
use std::{ffi::c_void, ops::Range};
pub use sys::{DebugLine, DebugTriangle};

/// How to color bodies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugShapeColor {
    /// A random color for each body.
    Instance,
    /// Convex shapes are green, scaled ones yellow, compounds orange and meshes red.
    ShapeType,
    /// Static bodies are gray, kinematic ones green and dynamic ones a random color each.
    #[default]
    MotionType,
    /// Static bodies are gray, kinematic ones green, dynamic ones yellow and sleeping ones red.
    Sleep,
    /// Static bodies are gray, sleeping ones light gray and active ones a random color for each
    /// island.
    Island,
    /// The color of the shape's physics material.
    Material,
}

/// How to color the constraints of soft bodies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugConstraintColor {
    /// A color for each type of constraint.
    #[default]
    Type,
    /// A color for each group that is solved in parallel. The remaining constraints are red.
    Group,
    /// As `Group`, with a gradient for the order within each group.
    Order,
}

/// Selects body, soft-body and joint overlays. The default draws solid shapes.
/// Jolt always draws sensors in wireframe.
#[derive(Clone, Copy, Debug)]
pub struct DebugDrawSettings {
    /// How to color bodies.
    pub shape_color: DebugShapeColor,
    /// How to color the constraints of soft bodies.
    pub constraint_color: DebugConstraintColor,
    /// Draw the shapes of all bodies.
    pub shapes: bool,
    /// Draw shapes in wireframe instead of solid.
    pub wireframe: bool,
    /// Draw a bounding box for each body.
    pub bounding_boxes: bool,
    /// Draw the origin and orientation of each body.
    pub world_transforms: bool,
    /// Draw the center of mass of each body.
    pub centers_of_mass: bool,
    /// Draw the velocity of each body.
    pub velocities: bool,
    /// Draw the mass of each body, and its inertia as an equivalent box.
    pub mass_and_inertia: bool,
    /// Draw the state of the sleeping algorithm for each body.
    pub sleep_stats: bool,
    /// Draw the support function used for convex collision detection.
    pub support_function: bool,
    /// With `support_function`, draw the direction that maps to each support point.
    pub support_directions: bool,
    /// Draw the faces found by collision detection.
    pub supporting_faces: bool,
    /// Draw the vertices of soft bodies.
    pub soft_body_vertices: bool,
    /// Draw the velocity of each soft body vertex.
    pub soft_body_vertex_velocities: bool,
    /// Draw the edge constraints of soft bodies.
    pub soft_body_edges: bool,
    /// Draw the bend constraints of soft bodies.
    pub soft_body_bends: bool,
    /// Draw the volume constraints of soft bodies.
    pub soft_body_volumes: bool,
    /// Draw the skin constraints of soft bodies.
    pub soft_body_skin: bool,
    /// Draw the long-range attachments of soft bodies.
    pub soft_body_long_range_attachments: bool,
    /// Draw the rods of soft bodies.
    pub soft_body_rods: bool,
    /// Draw the orientation and angular velocity of each soft body rod.
    pub soft_body_rod_states: bool,
    /// Draw the bend and twist constraints of soft body rods.
    pub soft_body_rod_bend_twist: bool,
    /// Draw the predicted bounds of soft bodies.
    pub soft_body_predicted_bounds: bool,
    /// Draw joints.
    pub joints: bool,
    /// Draw the limits of joints.
    pub joint_limits: bool,
    /// Draw the reference frames of joints.
    pub joint_reference_frames: bool,
}

impl Default for DebugDrawSettings {
    fn default() -> Self {
        Self {
            shape_color: DebugShapeColor::default(),
            constraint_color: DebugConstraintColor::default(),
            shapes: true,
            wireframe: false,
            bounding_boxes: false,
            world_transforms: false,
            centers_of_mass: false,
            velocities: false,
            mass_and_inertia: false,
            sleep_stats: false,
            support_function: false,
            support_directions: false,
            supporting_faces: false,
            soft_body_vertices: false,
            soft_body_vertex_velocities: false,
            soft_body_edges: false,
            soft_body_bends: false,
            soft_body_volumes: false,
            soft_body_skin: false,
            soft_body_long_range_attachments: false,
            soft_body_rods: false,
            soft_body_rod_states: false,
            soft_body_rod_bend_twist: false,
            soft_body_predicted_bounds: false,
            joints: false,
            joint_limits: false,
            joint_reference_frames: false,
        }
    }
}

/// Native label bytes, valid for the lifetime of the frame.
#[derive(Clone, Copy, Debug)]
pub struct DebugText<'a> {
    /// World position of the label.
    pub position: Position,
    /// RGBA bytes.
    pub color: [u8; 4],
    /// Text height in meters.
    pub height: f32,
    /// The label, normally UTF-8.
    pub text: &'a [u8],
}

/// Which geometry of a frame shows one body, to draw it in another place for example. Joints belong
/// to no body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugBody {
    /// Bits of the body's ID.
    pub body: u32,
    /// Indices into [`DebugFrame::triangles`].
    pub triangles: Range<usize>,
    /// Indices into [`DebugFrame::lines`].
    pub lines: Range<usize>,
}

/// Notes where the geometry of each body starts.
struct Marks {
    capture: *const sys::DebugCapture,
    bodies: Vec<DebugBody>,
}

impl Marks {
    /// The caller has exclusive access to the capture.
    unsafe fn counts(&self) -> [usize; 2] {
        // SAFETY: The caller supplies a live capture.
        unsafe {
            [
                sys::DebugCapture_triangles_len(self.capture),
                sys::DebugCapture_lines_len(self.capture),
            ]
        }
    }
}

unsafe extern "C" fn mark(marks: *mut c_void, body: *const sys::Body) -> bool {
    // SAFETY: Jolt draws on the thread that calls `DebugFrame::capture`, which keeps the marks and
    // the capture alive, and passes a live body.
    unsafe {
        let marks = &mut *marks.cast::<Marks>();
        let [triangles, lines] = marks.counts();
        marks.bodies.push(DebugBody {
            body: sys::Body_GetID(body),
            triangles: triangles..triangles,
            lines: lines..lines,
        });
    }
    true
}

/// A frame of world-space geometry. Colors are RGBA bytes. Geometry remains
/// available across simulation steps and can outlive the original world.
pub struct DebugFrame {
    capture: sys::Owned<sys::DebugCapture>,
    settings: sys::Owned<sys::BodyManager_DrawSettings>,
    bodies: Vec<DebugBody>,
}

impl Default for DebugFrame {
    fn default() -> Self {
        crate::initialize();
        // SAFETY: Jolt is initialized, which is all these constructors need.
        unsafe {
            Self {
                capture: sys::DebugCapture_new(),
                settings: sys::BodyManager_DrawSettings_new(),
                bodies: Vec::new(),
            }
        }
    }
}

impl World {
    /// Captures Jolt's highest-detail geometry. Use [`DebugFrame::capture`] to reuse storage.
    pub fn debug_draw(&mut self, settings: &DebugDrawSettings) -> DebugFrame {
        let mut frame = DebugFrame::default();
        frame.capture(self, settings);
        frame
    }
}

impl DebugFrame {
    /// Replaces this frame, retaining native buffer capacity.
    pub fn capture(&mut self, world: &mut World, settings: &DebugDrawSettings) {
        use sys::{BodyManager_EShapeColor as Color, ESoftBodyConstraintColor as Constraint};
        let color = match settings.shape_color {
            DebugShapeColor::Instance => Color::InstanceColor,
            DebugShapeColor::ShapeType => Color::ShapeTypeColor,
            DebugShapeColor::MotionType => Color::MotionTypeColor,
            DebugShapeColor::Sleep => Color::SleepColor,
            DebugShapeColor::Island => Color::IslandColor,
            DebugShapeColor::Material => Color::MaterialColor,
        };
        let constraint = match settings.constraint_color {
            DebugConstraintColor::Type => Constraint::ConstraintType,
            DebugConstraintColor::Group => Constraint::ConstraintGroup,
            DebugConstraintColor::Order => Constraint::ConstraintOrder,
        };
        let p = self.settings.as_ptr();
        // SAFETY: The frame owns the settings and the capture. It and the world are borrowed
        // exclusively.
        unsafe {
            sys::BodyManager_DrawSettings_set_mDrawShapeColor(p, color);
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyConstraintColor(p, constraint);
            sys::BodyManager_DrawSettings_set_mDrawShape(p, settings.shapes);
            sys::BodyManager_DrawSettings_set_mDrawShapeWireframe(p, settings.wireframe);
            sys::BodyManager_DrawSettings_set_mDrawBoundingBox(p, settings.bounding_boxes);
            sys::BodyManager_DrawSettings_set_mDrawWorldTransform(p, settings.world_transforms);
            sys::BodyManager_DrawSettings_set_mDrawCenterOfMassTransform(
                p,
                settings.centers_of_mass,
            );
            sys::BodyManager_DrawSettings_set_mDrawVelocity(p, settings.velocities);
            sys::BodyManager_DrawSettings_set_mDrawMassAndInertia(p, settings.mass_and_inertia);
            sys::BodyManager_DrawSettings_set_mDrawSleepStats(p, settings.sleep_stats);
            sys::BodyManager_DrawSettings_set_mDrawGetSupportFunction(p, settings.support_function);
            sys::BodyManager_DrawSettings_set_mDrawSupportDirection(p, settings.support_directions);
            sys::BodyManager_DrawSettings_set_mDrawGetSupportingFace(p, settings.supporting_faces);
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyVertices(p, settings.soft_body_vertices);
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyVertexVelocities(
                p,
                settings.soft_body_vertex_velocities,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyEdgeConstraints(
                p,
                settings.soft_body_edges,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyBendConstraints(
                p,
                settings.soft_body_bends,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyVolumeConstraints(
                p,
                settings.soft_body_volumes,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodySkinConstraints(
                p,
                settings.soft_body_skin,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyLRAConstraints(
                p,
                settings.soft_body_long_range_attachments,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyRods(p, settings.soft_body_rods);
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyRodStates(
                p,
                settings.soft_body_rod_states,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyRodBendTwistConstraints(
                p,
                settings.soft_body_rod_bend_twist,
            );
            sys::BodyManager_DrawSettings_set_mDrawSoftBodyPredictedBounds(
                p,
                settings.soft_body_predicted_bounds,
            );
            let mut marks = Marks {
                capture: self.capture.as_ptr(),
                bodies: std::mem::take(&mut self.bodies),
            };
            marks.bodies.clear();
            let filter = sys::BodyDrawFilter_from_callbacks(
                (&raw mut marks).cast(),
                &sys::BodyDrawFilterCallbacks {
                    ShouldDraw: Some(mark),
                },
            );
            sys::DebugCapture_draw(
                self.capture.as_ptr(),
                world.as_raw(),
                p,
                filter.as_ptr(),
                settings.joints,
                settings.joint_limits,
                settings.joint_reference_frames,
            );
            // Bodies come last, one after the other.
            let [mut triangles, mut lines] = marks.counts();
            for body in marks.bodies.iter_mut().rev() {
                body.triangles.end = std::mem::replace(&mut triangles, body.triangles.start);
                body.lines.end = std::mem::replace(&mut lines, body.lines.start);
            }
            self.bodies = marks.bodies;
        }
    }

    // The capture owns all four arrays until the next exclusive borrow.
    unsafe fn view<T>(&self, data: *const T, len: usize) -> &[T] {
        if len == 0 {
            &[]
        } else {
            // SAFETY: The caller passes an array owned by the capture, which stays unchanged during
            // this borrow.
            unsafe { std::slice::from_raw_parts(data, len) }
        }
    }

    /// The bodies in the world, with their part of the lines and triangles. They follow each other,
    /// and what shows joints comes before the first.
    pub fn bodies(&self) -> &[DebugBody] {
        &self.bodies
    }

    /// The captured lines.
    pub fn lines(&self) -> &[DebugLine] {
        let frame = self.capture.as_ptr();
        // SAFETY: The capture owns the array and reports its length.
        unsafe {
            self.view(
                sys::DebugCapture_lines_data(frame),
                sys::DebugCapture_lines_len(frame),
            )
        }
    }

    /// The captured triangles.
    pub fn triangles(&self) -> &[DebugTriangle] {
        let frame = self.capture.as_ptr();
        // SAFETY: The capture owns the array and reports its length.
        unsafe {
            self.view(
                sys::DebugCapture_triangles_data(frame),
                sys::DebugCapture_triangles_len(frame),
            )
        }
    }

    /// The captured labels.
    pub fn text(&self) -> impl ExactSizeIterator<Item = DebugText<'_>> {
        let frame = self.capture.as_ptr();
        // SAFETY: The capture owns the array and reports its length.
        let labels = unsafe {
            self.view(
                sys::DebugCapture_labels_data(frame),
                sys::DebugCapture_labels_len(frame),
            )
        };
        // SAFETY: As above.
        let bytes = unsafe {
            self.view(
                sys::DebugCapture_text_data(frame).cast::<u8>(),
                sys::DebugCapture_text_len(frame),
            )
        };
        labels.iter().map(move |label| DebugText {
            position: crate::math::to_position(label.position),
            color: label.color,
            height: label.height,
            text: &bytes[label.offset..label.offset + label.length],
        })
    }
}
