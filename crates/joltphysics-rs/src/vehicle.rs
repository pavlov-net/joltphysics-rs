//! Vehicles with wheels or tracks.

use crate::{
    BodyId, Error, ObjectLayer, Position, Rotation, Spring, Vector, World,
    handles::Handle,
    joint::{unit_axes, unit_axis},
    math::{read, to_array, to_position, to_rotation, to_vector},
    settings::settings,
    sys::*,
    world::{check, checked_vector},
};
use std::{
    f32::consts::{FRAC_PI_2, PI},
    sync::OnceLock,
};

/// A vehicle in one world. Removing the vehicle or its body invalidates all its handles.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VehicleId(Handle);

settings! {
    /// A wheel and its suspension. Directions are in the space of the body, and of any nonzero
    /// length.
    Wheel: WheelSettingsWVData {
        /// Where the suspension attaches to the body.
        position = mPosition: Vector,
        /// Direction in which the suspension extends.
        suspension_direction = mSuspensionDirection: Vector,
        /// Axis around which the wheel steers.
        steering_axis = mSteeringAxis: Vector,
        /// Direction that is up for the wheel, to add camber.
        up = mWheelUp: Vector,
        /// Direction in which the wheel rolls while it isn't steering, to add toe.
        forward = mWheelForward: Vector,
        /// Distance from `position` to the center of the wheel when the suspension is fully
        /// compressed.
        suspension_min = mSuspensionMinLength: f32,
        /// Distance from `position` to the center of the wheel when it hangs in the air.
        suspension_max = mSuspensionMaxLength: f32,
        /// How far the spring is compressed when the wheel hangs in the air.
        suspension_preload = mSuspensionPreloadLength: f32,
        /// How strongly the suspension pushes back.
        spring = mSuspensionSpring: Spring,
        /// Meters.
        radius = mRadius: f32,
        /// Meters.
        width = mWidth: f32,
        /// Resistance to changes in rotation, in kilogram square meters. Tracks use their own.
        inertia = mInertia: f32,
        /// Fraction of the rotation lost per second. Tracks use their own.
        angular_damping = mAngularDamping: f32,
        /// How far the wheel steers in radians. Zero for a wheel that doesn't steer.
        max_steer_angle = mMaxSteerAngle: f32,
        /// Newton meters that the brake applies. Tracks use their own.
        max_brake_torque = mMaxBrakeTorque: f32,
        /// Newton meters that the hand brake applies. Usually zero for the front wheels.
        max_hand_brake_torque = mMaxHandBrakeTorque: f32,
        ;
        /// Where the suspension and tire push on the body. None uses the point of contact.
        force_point: Option<Vector> = None,
        /// Friction along the tire for each slip ratio, as pairs that Jolt interpolates. None uses
        /// a typical tire. Tracks use their own.
        longitudinal_friction: Option<Vec<[f32; 2]>> = None,
        /// Friction across the tire for each slip angle in degrees, as for
        /// `longitudinal_friction`.
        lateral_friction: Option<Vec<[f32; 2]>> = None,
    }
}

settings! {
    /// Keeps the body level in corners by pushing a compressed wheel up and its opposite down.
    #[derive(Copy)]
    AntiRollBar: VehicleAntiRollBarData {
        /// Index of the left wheel.
        left = mLeftWheel: u32,
        /// Index of the right wheel.
        right = mRightWheel: u32,
        /// Newtons per meter of difference.
        stiffness = mStiffness: f32,
    }
}

settings! {
    /// Turns the throttle into torque.
    Engine: VehicleEngineSettingsData {
        /// Newton meters.
        max_torque = mMaxTorque: f32,
        /// Speed when idle, in rotations per minute.
        min_rpm = mMinRPM: f32,
        /// Highest speed in rotations per minute.
        max_rpm = mMaxRPM: f32,
        /// Resistance to changes in speed, in kilogram square meters.
        inertia = mInertia: f32,
        /// Fraction of the speed lost per second.
        angular_damping = mAngularDamping: f32,
        ;
        /// Fraction of the torque for each fraction of the highest speed, as pairs that Jolt
        /// interpolates. None uses a typical engine.
        torque_curve: Option<Vec<[f32; 2]>> = None,
    }
}

settings! {
    /// The gearbox and clutch.
    Transmission: VehicleTransmissionSettingsData {
        /// Shift by itself. Otherwise, use [`World::set_vehicle_gear`].
        automatic = mMode: bool,
        /// Seconds that shifting takes.
        switch_time = mSwitchTime: f32,
        /// Seconds until the clutch grips after shifting.
        clutch_release_time = mClutchReleaseTime: f32,
        /// Seconds to wait before shifting again.
        switch_latency = mSwitchLatency: f32,
        /// Engine speed at which to shift up.
        shift_up_rpm = mShiftUpRPM: f32,
        /// Engine speed at which to shift down.
        shift_down_rpm = mShiftDownRPM: f32,
        /// How strongly the clutch pulls the engine and wheels to the same speed. Tracks ignore
        /// this.
        clutch_strength = mClutchStrength: f32,
        ;
        /// Rotations of the engine for each one of the gearbox, from the first gear up.
        gears: Vec<f32> = default_gears()[0].clone(),
        /// The same for each reverse gear, as negative numbers.
        reverse_gears: Vec<f32> = default_gears()[1].clone(),
    }
}

/// The forward and reverse gears. The caller supplies live settings.
unsafe fn gears(native: *mut VehicleTransmissionSettings) -> [Vec<f32>; 2] {
    // SAFETY: The caller supplies live settings, and the vectors have room for every element.
    unsafe {
        [
            VehicleTransmissionSettings_mGearRatios(native),
            VehicleTransmissionSettings_mReverseGearRatios(native),
        ]
        .map(|list| {
            let mut ratios = vec![0.; Array_float_len(list)];
            Array_float_read(list, ratios.as_mut_ptr());
            ratios
        })
    }
}

fn default_gears() -> &'static [Vec<f32>; 2] {
    static GEARS: OnceLock<[Vec<f32>; 2]> = OnceLock::new();
    GEARS.get_or_init(|| {
        crate::initialize();
        // SAFETY: `initialize` registered Jolt's allocator. The settings outlive the call.
        unsafe { gears(VehicleTransmissionSettings_new().as_ptr()) }
    })
}

fn default_track_wheel() -> WheelSettingsTVData {
    crate::initialize();
    // SAFETY: `initialize` registered Jolt's allocator.
    unsafe { WheelSettingsTVData::defaults() }
}

settings! {
    /// Splits the torque of the engine between two wheels.
    #[derive(Copy)]
    Differential: VehicleDifferentialSettingsData {
        /// Index of the left wheel.
        left = mLeftWheel: Option<u32>,
        /// Index of the right wheel.
        right = mRightWheel: Option<u32>,
        /// Rotations of the gearbox for each one of the wheels.
        ratio = mDifferentialRatio: f32,
        /// How much of the torque goes to the right wheel, from zero through one.
        split = mLeftRightSplit: f32,
        /// Highest ratio between the speeds of the wheels. The slower one gets all torque beyond
        /// it. `f32::MAX` leaves the wheels free.
        limited_slip = mLimitedSlipRatio: f32,
        /// How much of the engine's torque this gets. The total of a vehicle must be one.
        torque = mEngineTorqueRatio: f32,
    }
}

settings! {
    /// Keeps a motorcycle upright and leans it into corners.
    #[derive(Copy)]
    Lean: MotorcycleControllerSettingsData {
        /// Radians.
        max_angle = mMaxLeanAngle: f32,
        /// How strongly it moves to the target angle.
        spring = mLeanSpringConstant: f32,
        /// How strongly it resists movement.
        damping = mLeanSpringDamping: f32,
        /// How strongly it corrects an error that remains. Jolt doesn't save that error with the
        /// state of a world, so replays can differ if this isn't zero.
        integration = mLeanSpringIntegrationCoefficient: f32,
        /// How fast it forgets that error while the wheels are in the air.
        integration_decay = mLeanSpringIntegrationCoefficientDecay: f32,
        /// How much of the last target to keep, from zero through one.
        smoothing = mLeanSmoothingFactor: f32,
    }
}

settings! {
    /// One of the two tracks of a tank.
    Track: VehicleTrackSettingsData {
        /// Resistance to changes in rotation, in kilogram square meters, with its wheels.
        inertia = mInertia: f32,
        /// Fraction of the rotation lost per second.
        angular_damping = mAngularDamping: f32,
        /// Newton meters that the brake applies.
        max_brake_torque = mMaxBrakeTorque: f32,
        /// Rotations of the gearbox for each one of the driven wheel.
        ratio = mDifferentialRatio: f32,
        ;
        /// Indices of the wheels in this track. The engine drives the first.
        wheels: Vec<u32> = Vec::new(),
        /// Friction along the track.
        longitudinal_friction: f32 = default_track_wheel().mLongitudinalFriction,
        /// Friction across the track.
        lateral_friction: f32 = default_track_wheel().mLateralFriction,
    }
}

/// How a vehicle moves.
#[derive(Debug, Clone, PartialEq)]
pub enum Drive {
    /// Like a car or motorcycle.
    Wheels {
        /// Turns the throttle into torque.
        engine: Engine,
        /// The gearbox and clutch.
        transmission: Transmission,
        /// The driven wheels.
        differentials: Vec<Differential>,
        /// Highest ratio between the speeds of the differentials, as for
        /// [`Differential::limited_slip`].
        limited_slip: f32,
        /// Balances a motorcycle.
        lean: Option<Lean>,
    },
    /// Like a tank. The tracks turn at different speeds to steer.
    Tracks {
        /// Turns the throttle into torque.
        engine: Engine,
        /// The gearbox.
        transmission: Transmission,
        /// The left and right track.
        tracks: [Track; 2],
    },
}

impl Drive {
    /// A car with Jolt's default engine and gears.
    pub fn wheels(differentials: Vec<Differential>) -> Self {
        Self::with_lean(differentials, None)
    }

    /// A motorcycle with Jolt's default engine and gears, driven by one wheel.
    pub fn motorcycle(driven_wheel: u32) -> Self {
        let differential = Differential {
            left: Some(driven_wheel),
            right: None,
            ..Differential::default()
        };
        Self::with_lean(vec![differential], Some(Lean::default()))
    }

    fn with_lean(differentials: Vec<Differential>, lean: Option<Lean>) -> Self {
        crate::initialize();
        // SAFETY: `initialize` registered Jolt's allocator.
        let data = unsafe { WheeledVehicleControllerSettingsData::defaults() };
        Self::Wheels {
            engine: Engine::from_data(data.mEngine),
            transmission: Transmission::from_data(data.mTransmission),
            differentials,
            limited_slip: data.mDifferentialLimitedSlipRatio,
            lean,
        }
    }

    /// A tank with Jolt's default engine and gears. Lists the wheels of each track, with the driven
    /// wheel first.
    pub fn tracks(left: Vec<u32>, right: Vec<u32>) -> Self {
        crate::initialize();
        // SAFETY: `initialize` registered Jolt's allocator. The settings outlive the calls.
        let (data, [gears, reverse_gears]) = unsafe {
            let native = TrackedVehicleControllerSettings_new();
            let n = native.as_ptr();
            (
                TrackedVehicleControllerSettingsData::read(n),
                gears(TrackedVehicleControllerSettings_mTransmission(n)),
            )
        };
        let [mut a, mut b] = data.mTracks.map(Track::from_data);
        (a.wheels, b.wheels) = (left, right);
        Self::Tracks {
            engine: Engine::from_data(data.mEngine),
            transmission: Transmission {
                gears,
                reverse_gears,
                ..Transmission::from_data(data.mTransmission)
            },
            tracks: [a, b],
        }
    }
}

/// How wheels find the ground.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum WheelCollision {
    /// Cast a ray. This is the cheapest.
    Ray,
    /// Cast a sphere of this radius, usually half the width of the wheel.
    Sphere(f32),
    /// Cast a cylinder in the shape of the wheel. This is the smoothest.
    #[default]
    Cylinder,
}

/// Describes a vehicle. Directions are in the space of its body.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleSettings {
    /// Direction that is up for the vehicle, of any nonzero length.
    pub up: Vector,
    /// Direction in which it drives, of any nonzero length.
    pub forward: Vector,
    /// Highest angle in radians between the vehicle and the opposite of gravity. The default of pi
    /// lets it roll over.
    pub max_pitch_roll: f32,
    /// All wheels. Other settings refer to them by index.
    pub wheels: Vec<Wheel>,
    /// Bars that keep it level.
    pub anti_roll_bars: Vec<AntiRollBar>,
    /// How the wheels find the ground.
    pub collision: WheelCollision,
    /// Steepest slope in radians on which rays and spheres find the ground. It is measured from the
    /// opposite of the world's gravity when the vehicle is added. Pi lets them stand on any surface.
    pub max_slope_angle: f32,
    /// The object layer that decides what the wheels collide with. None uses that of the body.
    pub layer: Option<ObjectLayer>,
    /// How it moves.
    pub drive: Drive,
}

impl VehicleSettings {
    /// Creates settings for a vehicle that drives along Z.
    pub fn new(wheels: Vec<Wheel>, drive: Drive) -> Self {
        Self {
            up: to_vector([0., 1., 0.]),
            forward: to_vector([0., 0., 1.]),
            max_pitch_roll: PI,
            wheels,
            anti_roll_bars: Vec::new(),
            collision: WheelCollision::default(),
            max_slope_angle: 80_f32.to_radians(),
            layer: None,
            drive,
        }
    }
}

/// What a wheel stands on.
#[derive(Debug, Clone, PartialEq)]
pub struct WheelContact {
    /// The body it touches, or None if that was removed since.
    pub body: Option<BodyId>,
    /// World position.
    pub position: Position,
    /// World-space direction away from the ground.
    pub normal: Vector,
    /// World-space velocity of the ground.
    pub velocity: Vector,
}

/// A wheel after the last collision step.
#[derive(Debug, Clone, PartialEq)]
pub struct WheelState {
    /// What the wheel stands on, or None in the air.
    pub contact: Option<WheelContact>,
    /// Distance from the start of the suspension to the center of the wheel.
    pub suspension_length: f32,
    /// Radians, positive to the left.
    pub steer_angle: f32,
    /// Radians that the wheel has turned, up to a full rotation.
    pub rotation: f32,
    /// Radians per second.
    pub angular_velocity: f32,
    /// How far the tire slips along and across its direction. These are the values that the friction
    /// curves take. Zero for tracks.
    pub slip: [f32; 2],
}

#[derive(Clone, Copy)]
enum Controller {
    Wheels(*mut WheeledVehicleController),
    Tracks(*mut TrackedVehicleController),
}

pub(crate) struct VehicleEntry {
    body: BodyId,
    // The constraint owns the controller and wheels. The physics system shares the constraint.
    native: Owned<VehicleConstraint>,
    controller: Controller,
    wheels: u32,
    gears: [usize; 2],
    // The body's own gravity factor, while the vehicle replaces gravity.
    gravity_factor: Option<f32>,
}

/// The curve must have points in order. The caller supplies a live curve.
unsafe fn set_curve(curve: *mut LinearCurve, points: Option<&[[f32; 2]]>) -> Result<(), Error> {
    let Some(points) = points else {
        return Ok(());
    };
    let valid = |[x, y]: &[f32; 2]| x.is_finite() && y.is_finite() && *y >= 0.;
    check(
        !points.is_empty()
            && points.iter().all(valid)
            && points.windows(2).all(|pair| pair[0][0] < pair[1][0]),
    )?;
    let points: Vec<_> = points
        .iter()
        .map(|&[x, y]| LinearCurve_PointData { mX: x, mY: y })
        .collect();
    // SAFETY: The caller supplies a live curve. Jolt copies the points.
    unsafe {
        Array_LinearCurve_Point_write(LinearCurve_mPoints(curve), points.as_ptr(), points.len());
    }
    Ok(())
}

impl Wheel {
    /// Converts the fields, and checks those that wheels in tracks also use.
    fn checked_data(&self) -> Result<WheelSettingsWVData, Error> {
        let mut data = self.data()?;
        data.mSuspensionDirection = unit_axis(self.suspension_direction)?;
        data.mSteeringAxis = unit_axis(self.steering_axis)?;
        (data.mWheelUp, data.mWheelForward) = unit_axes(self.up, self.forward)?;
        if let Some(point) = self.force_point {
            data.mSuspensionForcePoint = checked_vector(point)?;
            data.mEnableSuspensionForcePoint = true;
        }
        check(
            0. <= data.mSuspensionMinLength
                && data.mSuspensionMinLength <= data.mSuspensionMaxLength
                && data.mSuspensionPreloadLength >= 0.
                && data.mSuspensionSpring.mFrequency > 0.
                && data.mRadius > 0.
                && data.mWidth > 0.,
        )?;
        Ok(data)
    }

    /// Builds a wheel for a vehicle without tracks.
    fn native(&self) -> Result<Owned<WheelSettings>, Error> {
        let data = self.checked_data()?;
        check(
            data.mInertia > 0.
                && data.mAngularDamping >= 0.
                && data.mMaxSteerAngle.abs() <= FRAC_PI_2
                && data.mMaxBrakeTorque >= 0.
                && data.mMaxHandBrakeTorque >= 0.,
        )?;
        // SAFETY: `data` initialized Jolt, which copies the values.
        unsafe {
            let native = data.create();
            set_curve(
                WheelSettingsWV_mLongitudinalFriction(native.as_ptr()),
                self.longitudinal_friction.as_deref(),
            )?;
            set_curve(
                WheelSettingsWV_mLateralFriction(native.as_ptr()),
                self.lateral_friction.as_deref(),
            )?;
            Ok(native.upcast())
        }
    }

    /// Builds a wheel that is part of a track.
    fn tracked(&self, track: &Track) -> Result<Owned<WheelSettings>, Error> {
        let data = self.checked_data()?;
        // SAFETY: `data` initialized Jolt, which copies the values.
        unsafe {
            let wheel = data.create().upcast();
            let native = WheelSettingsTV_new();
            let n = native.as_ptr();
            let shared = WheelSettingsData::read(wheel.as_ptr());
            WheelSettings_write(WheelSettingsTV_as_WheelSettings(n), &raw const shared);
            WheelSettingsTV_set_mLongitudinalFriction(n, track.longitudinal_friction);
            WheelSettingsTV_set_mLateralFriction(n, track.lateral_friction);
            Ok(native.upcast())
        }
    }
}

/// The caller supplies live settings.
unsafe fn set_drivetrain(
    engine: &Engine,
    native_engine: *mut VehicleEngineSettings,
    transmission: &Transmission,
    native_transmission: *mut VehicleTransmissionSettings,
) -> Result<(), Error> {
    let (e, t) = (engine.data()?, transmission.data()?);
    let (gears, reverse) = (&transmission.gears, &transmission.reverse_gears);
    check(
        e.mMaxTorque >= 0.
            && 0. <= e.mMinRPM
            && e.mMinRPM <= e.mMaxRPM
            && e.mMaxRPM > 0.
            && e.mInertia > 0.
            && e.mAngularDamping >= 0.
            && t.mSwitchTime >= 0.
            && t.mClutchReleaseTime >= 0.
            && t.mSwitchLatency >= 0.
            && t.mClutchStrength > 0.
            && 0. < t.mShiftDownRPM
            && t.mShiftDownRPM < t.mShiftUpRPM
            && (!transmission.automatic || t.mShiftUpRPM < e.mMaxRPM)
            && !gears.is_empty()
            && gears.iter().all(|&gear| gear > 0. && gear.is_finite())
            && (!transmission.automatic || !reverse.is_empty())
            && reverse.iter().all(|&gear| gear < 0. && gear.is_finite()),
    )?;
    // SAFETY: The caller supplies live settings. Jolt copies the values.
    unsafe {
        VehicleEngineSettings_write(native_engine, &raw const e);
        set_curve(
            VehicleEngineSettings_mNormalizedTorque(native_engine),
            engine.torque_curve.as_deref(),
        )?;
        VehicleTransmissionSettings_write(native_transmission, &raw const t);
        Array_float_write(
            VehicleTransmissionSettings_mGearRatios(native_transmission),
            gears.as_ptr(),
            gears.len(),
        );
        Array_float_write(
            VehicleTransmissionSettings_mReverseGearRatios(native_transmission),
            reverse.as_ptr(),
            reverse.len(),
        );
    }
    Ok(())
}

impl Lean {
    fn native(&self, wheels: usize) -> Result<Owned<WheeledVehicleControllerSettings>, Error> {
        let data = self.data()?;
        check(
            wheels > 1
                && (0.0..FRAC_PI_2).contains(&data.mMaxLeanAngle)
                && data.mLeanSpringConstant >= 0.
                && data.mLeanSpringDamping >= 0.
                && data.mLeanSpringIntegrationCoefficient >= 0.
                && data.mLeanSpringIntegrationCoefficientDecay >= 0.
                && (0.0..=1.).contains(&data.mLeanSmoothingFactor),
        )?;
        // SAFETY: `data` initialized Jolt, which copies the values.
        Ok(unsafe { data.create() }.upcast())
    }
}

impl Drive {
    fn gears(&self) -> [usize; 2] {
        let (Self::Wheels { transmission, .. } | Self::Tracks { transmission, .. }) = self;
        [transmission.gears.len(), transmission.reverse_gears.len()]
    }

    fn native(&self, wheels: usize) -> Result<Owned<VehicleControllerSettings>, Error> {
        match self {
            Self::Wheels {
                engine,
                transmission,
                differentials,
                limited_slip,
                lean,
            } => {
                check(*limited_slip > 1.)?;
                let valid = |wheel: Option<u32>| wheel.is_none_or(|i| (i as usize) < wheels);
                let mut torque = 0.;
                let differentials = differentials
                    .iter()
                    .map(|d| {
                        let data = d.data()?;
                        check(
                            valid(d.left)
                                && valid(d.right)
                                && (d.left.is_some() || d.right.is_some())
                                && d.ratio > 0.
                                && (0.0..=1.).contains(&d.split)
                                && d.limited_slip > 1.
                                && d.torque >= 0.,
                        )?;
                        torque += d.torque;
                        Ok(data)
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                // Jolt distributes the torque without checking that it adds up.
                check(differentials.is_empty() || (torque - 1.).abs() < 1e-6)?;
                // SAFETY: `data` initialized Jolt. It copies the values.
                unsafe {
                    let native = match lean {
                        Some(lean) => lean.native(wheels)?,
                        None => WheeledVehicleControllerSettings_new(),
                    };
                    let n = native.as_ptr();
                    set_drivetrain(
                        engine,
                        WheeledVehicleControllerSettings_mEngine(n),
                        transmission,
                        WheeledVehicleControllerSettings_mTransmission(n),
                    )?;
                    Array_VehicleDifferentialSettings_write(
                        WheeledVehicleControllerSettings_mDifferentials(n),
                        differentials.as_ptr(),
                        differentials.len(),
                    );
                    WheeledVehicleControllerSettings_set_mDifferentialLimitedSlipRatio(
                        n,
                        *limited_slip,
                    );
                    Ok(native.upcast())
                }
            }
            Self::Tracks {
                engine,
                transmission,
                tracks,
            } => {
                // SAFETY: Adding a vehicle needs a world, which initialized Jolt. It copies the
                // values.
                unsafe {
                    let native = TrackedVehicleControllerSettings_new();
                    let n = native.as_ptr();
                    set_drivetrain(
                        engine,
                        TrackedVehicleControllerSettings_mEngine(n),
                        transmission,
                        TrackedVehicleControllerSettings_mTransmission(n),
                    )?;
                    for (i, track) in tracks.iter().enumerate() {
                        let mut data = track.data()?;
                        let Some(&driven) = track.wheels.first() else {
                            return Err(Error::InvalidValue);
                        };
                        data.mDrivenWheel = driven;
                        check(
                            data.mInertia > 0.
                                && data.mAngularDamping >= 0.
                                && data.mMaxBrakeTorque >= 0.
                                && data.mDifferentialRatio > 0.
                                && track.longitudinal_friction >= 0.
                                && track.longitudinal_friction.is_finite()
                                && track.lateral_friction >= 0.
                                && track.lateral_friction.is_finite(),
                        )?;
                        let native = TrackedVehicleControllerSettings_mTracks(n, i);
                        VehicleTrackSettings_write(native, &raw const data);
                        Array_unsigned_int_write(
                            VehicleTrackSettings_mWheels(native),
                            track.wheels.as_ptr(),
                            track.wheels.len(),
                        );
                    }
                    Ok(native.upcast())
                }
            }
        }
    }
}

impl VehicleSettings {
    fn native_wheels(&self) -> Result<Vec<Owned<WheelSettings>>, Error> {
        let Drive::Tracks { tracks, .. } = &self.drive else {
            return self.wheels.iter().map(Wheel::native).collect();
        };
        // Jolt reads the track of every wheel, so each needs exactly one.
        let mut owner = vec![None; self.wheels.len()];
        for track in tracks {
            for &wheel in &track.wheels {
                let slot = owner.get_mut(wheel as usize).ok_or(Error::InvalidValue)?;
                check(slot.replace(track).is_none())?;
            }
        }
        self.wheels
            .iter()
            .zip(owner)
            .map(|(wheel, track)| wheel.tracked(track.ok_or(Error::InvalidValue)?))
            .collect()
    }

    fn native(&self) -> Result<Owned<VehicleConstraintSettings>, Error> {
        check(
            !self.wheels.is_empty()
                && i32::try_from(self.wheels.len()).is_ok()
                && (0.0..=PI).contains(&self.max_pitch_roll)
                && (0.0..=PI).contains(&self.max_slope_angle),
        )?;
        let bars = self
            .anti_roll_bars
            .iter()
            .map(|bar| {
                let count = self.wheels.len();
                check(
                    (bar.left as usize) < count
                        && (bar.right as usize) < count
                        && bar.stiffness >= 0.,
                )?;
                bar.data()
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let wheels = self.native_wheels()?;
        let drive = self.drive.native(wheels.len())?;
        let (up, forward) = unit_axes(self.up, self.forward)?;
        // SAFETY: The wheels initialized Jolt. It copies the values and retains the wheels and the
        // controller.
        unsafe {
            let data = VehicleConstraintSettingsData {
                mUp: up,
                mForward: forward,
                mMaxPitchRollAngle: self.max_pitch_roll,
                ..VehicleConstraintSettingsData::defaults()
            };
            let native = data.create();
            let n = native.as_ptr();
            Array_VehicleAntiRollBar_write(
                VehicleConstraintSettings_mAntiRollBars(n),
                bars.as_ptr(),
                bars.len(),
            );
            let list = VehicleConstraintSettings_mWheels(n);
            Array_Ref_WheelSettings_reserve(list, wheels.len());
            let shared = Ref_WheelSettings_new();
            for wheel in &wheels {
                Ref_WheelSettings_set(shared.as_ptr(), wheel.as_ptr());
                Array_Ref_WheelSettings_push(list, shared.as_ptr());
            }
            Ref_VehicleControllerSettings_set(
                VehicleConstraintSettings_mController(n),
                drive.as_ptr(),
            );
            Ok(native)
        }
    }

    /// Up is a unit vector in world space.
    fn tester(
        &self,
        layer: ObjectLayer,
        up: [f32; 3],
    ) -> Result<Owned<VehicleCollisionTester>, Error> {
        let (up, slope) = (&raw const up, self.max_slope_angle);
        // SAFETY: Jolt copies the values.
        Ok(unsafe {
            match self.collision {
                WheelCollision::Ray => VehicleCollisionTesterRay_new(layer, up, slope).upcast(),
                WheelCollision::Sphere(radius) => {
                    check(radius > 0. && radius.is_finite())?;
                    VehicleCollisionTesterCastSphere_new(layer, radius, up, slope).upcast()
                }
                WheelCollision::Cylinder => {
                    VehicleCollisionTesterCastCylinder_new(layer, 0.1).upcast()
                }
            }
        })
    }
}

/// Methods that take a [`VehicleId`] return [`Error::InvalidVehicle`] or None for a vehicle that was
/// removed or belongs to another world.
impl World {
    /// Turns a dynamic rigid body into a vehicle. It must stay dynamic for as long as the vehicle
    /// exists, able to move along at least one axis, and can only be part of one vehicle.
    pub fn add_vehicle(
        &mut self,
        body: &BodyId,
        settings: &VehicleSettings,
    ) -> Result<VehicleId, Error> {
        if !self.contains(body) || self.vehicle_of(body).is_some() {
            return Err(Error::InvalidValue);
        }
        if !self.mass(body)?.is_finite() {
            return Err(Error::InvalidMotion);
        }
        let layer = settings.layer.unwrap_or_else(|| self.object_layer(body));
        self.check_layer(layer)?;
        let native = settings.native()?;
        let up = unit_axis(to_array(self.gravity()).map(|x| -x)).or_else(|_| {
            let up = unit_axis(settings.up)?;
            // SAFETY: The body is live, and the values outlive the calls.
            Ok::<_, Error>(unsafe {
                let rotation =
                    read(|q| BodyInterface_GetRotation_into(self.bodies(), body.bits(), q));
                read(|v| Quat_mul_Vec3_const_into(&raw const rotation, &raw const up, v))
            })
        })?;
        let tester = settings.tester(layer, up)?;
        let owner = self.exclusive_body(body);
        // SAFETY: The body is live, and removing it removes the vehicle first. The world is
        // borrowed exclusively. Jolt retains the tester and the constraint.
        unsafe {
            let native = VehicleConstraint_new(owner, native.as_ptr());
            let n = native.as_ptr();
            VehicleConstraint_SetVehicleCollisionTester(n, tester.as_ptr());
            let controller = VehicleConstraint_GetController(n);
            let controller = match settings.drive {
                Drive::Wheels { .. } => {
                    Controller::Wheels(WheeledVehicleController_from_VehicleController(controller))
                }
                Drive::Tracks { .. } => {
                    Controller::Tracks(TrackedVehicleController_from_VehicleController(controller))
                }
            };
            PhysicsSystem_AddConstraint(self.as_raw(), VehicleConstraint_as_Constraint(n));
            PhysicsSystem_AddStepListener(
                self.as_raw(),
                VehicleConstraint_as_PhysicsStepListener(n),
            );
            let id = VehicleId(self.vehicles.insert_with(|_| VehicleEntry {
                body: body.clone(),
                native,
                controller,
                wheels: settings.wheels.len() as u32,
                gears: settings.drive.gears(),
                gravity_factor: None,
            }));
            self.vehicle_bodies.insert(body.bits(), id.clone());
            self.structure_changed();
            Ok(id)
        }
    }

    /// Removes a vehicle but keeps its body, which follows gravity again. Returns false if it is no longer present.
    pub fn remove_vehicle(&mut self, id: &VehicleId) -> bool {
        self.reset_vehicle_gravity(id);
        let Some(entry) = self.vehicles.remove(&id.0) else {
            return false;
        };
        self.vehicle_bodies.remove(&entry.body.bits());
        let native = entry.native.as_ptr();
        // SAFETY: `add_vehicle` added both. The entry keeps the constraint alive until they are
        // gone.
        unsafe {
            PhysicsSystem_RemoveStepListener(
                self.as_raw(),
                VehicleConstraint_as_PhysicsStepListener(native),
            );
            PhysicsSystem_RemoveConstraint(self.as_raw(), VehicleConstraint_as_Constraint(native));
        }
        self.structure_changed();
        true
    }

    /// The vehicle that a body is part of.
    pub fn vehicle_of(&self, body: &BodyId) -> Option<VehicleId> {
        let id = self.vehicle_bodies.get(&body.bits())?;
        (self.vehicles.get(&id.0)?.body == *body).then(|| id.clone())
    }

    /// The body of a vehicle.
    pub fn vehicle_body(&self, id: &VehicleId) -> Option<&BodyId> {
        Some(&self.vehicles.get(&id.0)?.body)
    }

    /// The native constraint, until the vehicle is removed. Raw operations must keep it in the
    /// world.
    pub fn vehicle_as_raw(&self, id: &VehicleId) -> Option<*mut VehicleConstraint> {
        Some(self.vehicles.get(&id.0)?.native.as_ptr())
    }

    fn vehicle(&self, id: &VehicleId) -> Result<&VehicleEntry, Error> {
        self.vehicles.get(&id.0).ok_or(Error::InvalidVehicle)
    }

    fn wake_vehicle(&mut self, id: &VehicleId) {
        let body = self.vehicle_body(id).expect("checked vehicle").bits();
        // SAFETY: Removing a body removes its vehicle first, so the body is live.
        unsafe { BodyInterface_ActivateBody(self.bodies_mut(), body) }
    }

    /// Drives a vehicle with wheels until the next call. Wakes it unless only the brakes are used.
    ///
    /// `forward` is the throttle, from -1 for reverse through 1. `right` steers from -1 for left
    /// through 1 for right. Both brakes go from 0 through 1.
    pub fn drive_vehicle(
        &mut self,
        id: &VehicleId,
        forward: f32,
        right: f32,
        brake: f32,
        hand_brake: f32,
    ) -> Result<(), Error> {
        let Controller::Wheels(controller) = self.vehicle(id)?.controller else {
            return Err(Error::InvalidVehicle);
        };
        check(
            forward.abs() <= 1.
                && right.abs() <= 1.
                && (0.0..=1.).contains(&brake)
                && (0.0..=1.).contains(&hand_brake),
        )?;
        // SAFETY: The entry keeps the controller alive, and the world is borrowed exclusively.
        unsafe {
            WheeledVehicleController_SetDriverInput(controller, forward, right, brake, hand_brake);
        }
        if forward != 0. || right != 0. {
            self.wake_vehicle(id);
        }
        Ok(())
    }

    /// Drives a vehicle with tracks until the next call. Wakes it unless only the brake is used.
    ///
    /// `forward` is the throttle, from -1 for reverse through 1. The speed of each track is
    /// multiplied by `left` or `right`, from -1 through 1 but not zero. Opposite signs turn it on
    /// the spot. The brake goes from 0 through 1.
    pub fn drive_tracks(
        &mut self,
        id: &VehicleId,
        forward: f32,
        left: f32,
        right: f32,
        brake: f32,
    ) -> Result<(), Error> {
        let Controller::Tracks(controller) = self.vehicle(id)?.controller else {
            return Err(Error::InvalidVehicle);
        };
        let ratio = |value: f32| (1e-3..=1.).contains(&value.abs());
        check(forward.abs() <= 1. && ratio(left) && ratio(right) && (0.0..=1.).contains(&brake))?;
        // SAFETY: The entry keeps the controller alive, and the world is borrowed exclusively.
        unsafe {
            TrackedVehicleController_SetDriverInput(controller, forward, left, right, brake);
        }
        if forward != 0. {
            self.wake_vehicle(id);
        }
        Ok(())
    }

    fn vehicle_drivetrain(entry: &VehicleEntry) -> (*mut VehicleEngine, *mut VehicleTransmission) {
        // SAFETY: The entry keeps the controller and its parts alive.
        unsafe {
            match entry.controller {
                Controller::Wheels(c) => (
                    WheeledVehicleController_GetEngine(c),
                    WheeledVehicleController_GetTransmission(c),
                ),
                Controller::Tracks(c) => (
                    TrackedVehicleController_GetEngine(c),
                    TrackedVehicleController_GetTransmission(c),
                ),
            }
        }
    }

    /// Selects a gear for a manual transmission: 1 and up for the forward gears, -1 and down for
    /// reverse, or 0 for neutral. The clutch goes from 0 for released through 1 for engaged.
    pub fn set_vehicle_gear(
        &mut self,
        id: &VehicleId,
        gear: i32,
        clutch: f32,
    ) -> Result<(), Error> {
        let entry = self.vehicle(id)?;
        let count = entry.gears[usize::from(gear < 0)];
        check(gear.unsigned_abs() as usize <= count && (0.0..=1.).contains(&clutch))?;
        // SAFETY: The entry keeps the transmission alive, and the world is borrowed exclusively.
        unsafe { VehicleTransmission_Set(Self::vehicle_drivetrain(entry).1, gear, clutch) }
        self.wake_vehicle(id);
        Ok(())
    }

    /// The current gear, numbered as for [`Self::set_vehicle_gear`].
    pub fn vehicle_gear(&self, id: &VehicleId) -> Option<i32> {
        let entry = self.vehicle(id).ok()?;
        // SAFETY: The entry keeps the transmission alive. Only a step changes it.
        Some(unsafe { VehicleTransmission_GetCurrentGear(Self::vehicle_drivetrain(entry).1) })
    }

    /// The speed of the engine in rotations per minute.
    pub fn vehicle_rpm(&self, id: &VehicleId) -> Option<f32> {
        let entry = self.vehicle(id).ok()?;
        // SAFETY: The entry keeps the engine alive. Only a step changes it.
        Some(unsafe { VehicleEngine_GetCurrentRPM(Self::vehicle_drivetrain(entry).0) })
    }

    fn reset_vehicle_gravity(&mut self, id: &VehicleId) {
        let Some(entry) = self.vehicles.get_mut(&id.0) else {
            return;
        };
        let Some(factor) = entry.gravity_factor.take() else {
            return;
        };
        let (native, body) = (entry.native.as_ptr(), entry.body.bits());
        // SAFETY: Removing a body removes its vehicle first, so both are live.
        unsafe {
            VehicleConstraint_ResetGravityOverride(native);
            BodyInterface_SetGravityFactor(self.bodies_mut(), body, factor);
        }
    }

    /// Replaces gravity for one vehicle, for example to drive on a loop. None uses gravity again,
    /// with the factor that the body had before. Wakes the vehicle.
    pub fn set_vehicle_gravity(
        &mut self,
        id: &VehicleId,
        gravity: Option<Vector>,
    ) -> Result<(), Error> {
        let entry = self.vehicle(id)?;
        if let Some(gravity) = gravity {
            let gravity = checked_vector(gravity)?;
            let factor = match entry.gravity_factor {
                Some(factor) => factor,
                None => self.gravity_factor(&entry.body),
            };
            let entry = self.vehicles.get_mut(&id.0).expect("checked vehicle");
            entry.gravity_factor = Some(factor);
            // SAFETY: The entry keeps the constraint alive, and the world is borrowed exclusively.
            unsafe {
                VehicleConstraint_OverrideGravity(entry.native.as_ptr(), &raw const gravity);
            }
        } else {
            self.reset_vehicle_gravity(id);
        }
        self.wake_vehicle(id);
        Ok(())
    }

    /// The state of a wheel, or None if it doesn't exist.
    pub fn vehicle_wheel(&self, id: &VehicleId, wheel: u32) -> Option<WheelState> {
        let entry = self.vehicle(id).ok()?;
        if wheel >= entry.wheels {
            return None;
        }
        // SAFETY: The entry keeps the wheel alive, and its type follows from the controller. Only a
        // step changes it.
        unsafe {
            let w = VehicleConstraint_GetWheel_u32(entry.native.as_ptr(), wheel);
            let slip = match entry.controller {
                Controller::Wheels(_) => {
                    let w = WheelWV_from_Wheel(w);
                    [WheelWV_mLongitudinalSlip(w), WheelWV_mLateralSlip(w)]
                }
                Controller::Tracks(_) => [0.; 2],
            };
            Some(WheelState {
                contact: Wheel_HasContact(w).then(|| WheelContact {
                    body: self.body_id_from_bits(Wheel_GetContactBodyID(w)),
                    position: to_position(read(|p| Wheel_GetContactPosition_into(w, p))),
                    normal: to_vector(read(|n| Wheel_GetContactNormal_into(w, n))),
                    velocity: to_vector(read(|v| Wheel_GetContactPointVelocity_into(w, v))),
                }),
                suspension_length: Wheel_GetSuspensionLength(w),
                steer_angle: Wheel_GetSteerAngle(w),
                rotation: Wheel_GetRotationAngle(w),
                angular_velocity: Wheel_GetAngularVelocity(w),
                slip,
            })
        }
    }

    /// Where to draw a wheel, relative to the body of the vehicle. The model of the wheel must have
    /// X as its axle and Y up. Combine this with the pose of the body, which can be interpolated.
    pub fn vehicle_wheel_pose(&self, id: &VehicleId, wheel: u32) -> Option<(Vector, Rotation)> {
        let entry = self.vehicle(id).ok()?;
        if wheel >= entry.wheels {
            return None;
        }
        // Jolt's wheel space has X pointing left when Y is up and Z is forward.
        let (right, up) = ([-1., 0., 0.], [0., 1., 0.]);
        // SAFETY: The entry keeps the wheel alive. Only a step changes it.
        unsafe {
            let native = entry.native.as_ptr();
            let matrix: [f32; 16] = read(|m| {
                VehicleConstraint_GetWheelLocalTransform_into(
                    native,
                    wheel,
                    &raw const right,
                    &raw const up,
                    m,
                );
            });
            let rotation = read(|q| Mat44_GetQuaternion_into(&raw const matrix, q));
            Some((
                to_vector([matrix[12], matrix[13], matrix[14]]),
                to_rotation(rotation),
            ))
        }
    }
}
