//! Appy — bone-level in-place gestures.
//!
//! # Design (after user feedback)
//!
//! Appy stays in ONE spot (HOME) — no walking around, no leaving the frame.
//! All "commands" are gestures composed from named bones inside `RO_Kis.glb`:
//!
//!   Greet       → raise right arm, wave at elbow, tilt head up
//!   LookAtUser  → tilt head up, subtle lean
//!   OpenFolder  → point right arm toward folder
//!   FileIt      → point + down motion (right arm + slight body dip)
//!   Celebrate   → both arms up, head back, antenna bounce
//!   Glitch      → head shake, antenna twitch, shoulder jitter
//!
//! Antenna and spine get a gentle always-on idle wiggle so Appy never looks
//! frozen between messages.
//!
//! The cat (`Cat_body_003`) is hidden — user wants her gone for now. Bringing
//! her back is one line: remove the `Visibility::Hidden` insert in
//! `tag_entities_once`.
//!
//! # Bone naming (from scene introspection)
//!
//!   Head_Bone, Neck_Bone_0/1, Spine_Bone, Antenna_Bone,
//!   Shoulder_L/R, Forearm_L/R, Hand_L/R,
//!   Finger_L_0..2, Finger_R_0..2,
//!   Hip_L/R, Leg_L/R, Stand_Bone
//!
//! # Rest-pose discipline
//!
//! Every bone we animate has its initial Transform captured in a `BoneRest`
//! component. Each frame we write `tf.rotation = rest.rotation * delta` so
//! the authored rig pose is preserved between gestures.
//!
//! # Tuning caveat
//!
//! Bone local axes depend on how the rig was authored in Blender. If a gesture
//! looks like the arm is rotating around the wrong axis, swap the
//! `Quat::from_rotation_X/Y/Z` in the relevant helper. One-line fix.

use bevy::prelude::*;

use crate::personality::{AppyCommand, DebugMood};

// Desk top surface is at y ≈ 0.06 (desk cuboid is 0.12 tall centered at y=0).
// HOME.y = 0.06 plants Appy's feet on the desk surface.
const HOME: Vec3 = Vec3::new(0.0, 0.06, 0.35);
// Smaller Appy → more visual breathing room for gestures and future motion.
const APPY_SCALE: f32 = 0.30;

pub struct AppyPlugin;

impl Plugin for AppyPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AppyState>()
            .add_systems(Startup, spawn_scene_container)
            .add_systems(
                Update,
                (
                    tag_entities_once,
                    tick_gesture,
                    animate_body,
                    animate_bones,
                ),
            );
    }
}

// ─────────────────────────────────────────────────────────────────────
//  Markers + rest pose
// ─────────────────────────────────────────────────────────────────────

#[derive(Component)]
struct SceneContainer;

#[derive(Component)]
pub struct AppyBody;

/// Identifies a specific bone we care about animating.
#[derive(Component, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BoneKind {
    Head,
    Antenna,
    Spine,
    ShoulderR,
    ForearmR,
    HandR,
    ShoulderL,
    ForearmL,
    HandL,
}

/// Rest pose captured from the GLB on load. We compose gestures on top.
#[derive(Component, Clone, Copy)]
pub struct BoneRest {
    pub rotation: Quat,
    pub translation: Vec3,
}

// ─────────────────────────────────────────────────────────────────────
//  Appy state (no walking — only gesture timer)
// ─────────────────────────────────────────────────────────────────────

#[derive(Resource)]
pub struct AppyState {
    pub target_e: f32,
    pub target_p: f32,
    pub target_f: f32,
    pub target_c: f32,
    pub current_e: f32,
    pub current_p: f32,
    pub current_f: f32,
    pub current_c: f32,
    pub mood: DebugMood,

    pub current_command: Option<AppyCommand>,
    pub gesture_timer: f32,
    pub gesture_duration: f32,
}

impl Default for AppyState {
    fn default() -> Self {
        let listening = DebugMood::Listening.axes();
        Self {
            target_e: listening[0],
            target_p: listening[1],
            target_f: listening[2],
            target_c: listening[3],
            current_e: listening[0],
            current_p: listening[1],
            current_f: listening[2],
            current_c: listening[3],
            mood: DebugMood::Listening,
            current_command: None,
            gesture_timer: 0.0,
            gesture_duration: 0.0,
        }
    }
}

impl AppyState {
    pub fn set_mood(&mut self, mood: DebugMood) {
        let [e, p, f, c] = mood.axes();
        self.target_e = e;
        self.target_p = p;
        self.target_f = f;
        self.target_c = c;
        self.mood = mood;
    }

    pub fn trigger(&mut self, cmd: AppyCommand) {
        self.current_command = Some(cmd);
        self.gesture_timer = 0.0;
        self.gesture_duration = gesture_duration(cmd);
    }
}

fn gesture_duration(cmd: AppyCommand) -> f32 {
    match cmd {
        AppyCommand::Greet => 2.8,
        AppyCommand::LookAtUser => 2.2,
        AppyCommand::OpenFolder => 1.8,
        AppyCommand::FileIt => 2.0,
        AppyCommand::Celebrate => 2.6,
        AppyCommand::Glitch => 1.2,
    }
}

// ─────────────────────────────────────────────────────────────────────
//  Spawn + tag
// ─────────────────────────────────────────────────────────────────────

fn spawn_scene_container(mut commands: Commands, asset_server: Res<AssetServer>) {
    let scene: Handle<Scene> =
        asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/RO_Kis.glb"));
    // Spawn hidden so the viewer doesn't see the ugly intermediate state
    // (T-pose at origin, scale 1.0, cat still visible) while we wait for
    // the GLB graph to finish streaming and `tag_entities_once` to run.
    // `tag_entities_once` flips us back to `Visibility::Inherited` once
    // bones are tagged, cat is hidden, and armature is moved/scaled.
    commands.spawn((
        SceneRoot(scene),
        Transform::IDENTITY,
        Visibility::Hidden,
        SceneContainer,
    ));
}

/// One-shot — walks the newly-loaded scene graph, tags Armature + bones,
/// hides cat meshes.
fn tag_entities_once(
    mut commands: Commands,
    mut done: Local<bool>,
    mut logged: Local<bool>,
    named: Query<(Entity, &Name, &Transform)>,
    container: Query<Entity, With<SceneContainer>>,
) {
    if *done {
        return;
    }
    let total = named.iter().count();
    if total < 6 {
        return;
    }

    if !*logged {
        *logged = true;
        info!("=== RO_Kis.glb scene ({} named entities) ===", total);
    }

    let mut armature_id: Option<Entity> = None;
    let mut tagged_bones = 0;
    let mut hidden_cat = 0;

    for (e, n, tf) in &named {
        let name = n.as_str();

        // Hide the cat — user doesn't want her for now.
        // Re-enable by deleting this branch.
        if name.starts_with("Cat_body") {
            commands.entity(e).insert(Visibility::Hidden);
            hidden_cat += 1;
            continue;
        }

        let kind = match name {
            "Armature" => {
                armature_id = Some(e);
                None
            }
            "Head_Bone" => Some(BoneKind::Head),
            "Antenna_Bone" => Some(BoneKind::Antenna),
            "Spine_Bone" => Some(BoneKind::Spine),
            "Shoulder_R" => Some(BoneKind::ShoulderR),
            "Forearm_R" => Some(BoneKind::ForearmR),
            "Hand_R" => Some(BoneKind::HandR),
            "Shoulder_L" => Some(BoneKind::ShoulderL),
            "Forearm_L" => Some(BoneKind::ForearmL),
            "Hand_L" => Some(BoneKind::HandL),
            _ => None,
        };

        if let Some(k) = kind {
            commands.entity(e).insert((
                k,
                BoneRest {
                    rotation: tf.rotation,
                    translation: tf.translation,
                },
            ));
            tagged_bones += 1;
        }
    }

    if let Some(e) = armature_id {
        commands.entity(e).insert((
            AppyBody,
            Transform::from_translation(HOME).with_scale(Vec3::splat(APPY_SCALE)),
        ));
    }

    if armature_id.is_some() && tagged_bones >= 6 {
        *done = true;
        // Now that the armature is at HOME + APPY_SCALE, cat is hidden,
        // and bones are tagged, it's safe to show the viewer the scene.
        // This avoids the one-frame glitch where Appy would pop from
        // "giant T-pose at origin with cat" into the desk pose.
        for e in &container {
            commands.entity(e).insert(Visibility::Inherited);
        }
        info!(
            "[scene] Tagged {} bones, hidden {} cat meshes. Appy body ready.",
            tagged_bones, hidden_cat
        );
    }
}

// ─────────────────────────────────────────────────────────────────────
//  Systems
// ─────────────────────────────────────────────────────────────────────

fn tick_gesture(time: Res<Time>, mut state: ResMut<AppyState>) {
    let dt = time.delta_secs();

    // Lerp mood axes
    state.current_e += (state.target_e - state.current_e) * 3.0 * dt;
    state.current_p += (state.target_p - state.current_p) * 1.5 * dt;
    state.current_f += (state.target_f - state.current_f) * 1.0 * dt;
    state.current_c += (state.target_c - state.current_c) * 2.0 * dt;

    // Tick gesture timer
    if state.current_command.is_some() {
        state.gesture_timer += dt;
        if state.gesture_timer >= state.gesture_duration {
            state.current_command = None;
            state.gesture_timer = 0.0;
        }
    }
}

/// Gentle whole-body bob + sway. No walking — just keep Appy alive.
fn animate_body(
    time: Res<Time>,
    state: Res<AppyState>,
    mut q: Query<&mut Transform, With<AppyBody>>,
) {
    let t = time.elapsed_secs();
    let energy = state.current_e;
    // Only-positive bob: Appy never sinks INTO the desk. Feet stay planted,
    // body lifts slightly on toes during higher-energy moments.
    let bob_raw = (t * (1.6 + energy * 2.2)).sin();
    let bob = bob_raw.max(0.0) * (0.003 + energy * 0.010);
    let sway = (t * 0.9).sin() * (1.0 - state.current_f) * 0.025;
    let lean = (state.current_p - 0.5) * 0.03;

    // Command-driven whole-body overlay
    let (extra_y, extra_yaw, extra_pitch) = body_overlay(
        state.current_command,
        state.gesture_timer,
        state.gesture_duration,
        t,
    );

    for mut tf in &mut q {
        tf.translation.x = HOME.x;
        tf.translation.y = HOME.y + bob + extra_y;
        tf.translation.z = HOME.z;
        tf.rotation = Quat::from_euler(EulerRot::YXZ, sway + extra_yaw, lean + extra_pitch, 0.0);
        tf.scale = Vec3::splat(APPY_SCALE);
    }
}

fn body_overlay(cmd: Option<AppyCommand>, timer: f32, dur: f32, t: f32) -> (f32, f32, f32) {
    let Some(cmd) = cmd else {
        return (0.0, 0.0, 0.0);
    };
    let p = if dur > 0.0 {
        (timer / dur).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let env = (p * std::f32::consts::PI).sin();

    match cmd {
        AppyCommand::Celebrate => {
            // Hops — sin envelope * high-freq bob
            let hop = (timer * 5.0).sin().abs();
            ((hop * 0.18) * env, env * std::f32::consts::TAU, 0.0)
        }
        AppyCommand::Glitch => {
            // Whole-body jitter
            let jit = (t * 38.0).sin() * 0.03 * env;
            (jit, (t * 33.0).sin() * 0.12 * env, 0.0)
        }
        AppyCommand::Greet | AppyCommand::LookAtUser => {
            // Lean subtly toward user
            (0.0, 0.0, -env * 0.03)
        }
        _ => (0.0, 0.0, 0.0),
    }
}

/// Per-bone gesture driver. Composes: `rest.rotation * idle * command_overlay`.
fn animate_bones(
    time: Res<Time>,
    state: Res<AppyState>,
    mut q: Query<(&BoneKind, &BoneRest, &mut Transform)>,
) {
    let t = time.elapsed_secs();
    let cmd = state.current_command;
    let timer = state.gesture_timer;
    let dur = state.gesture_duration;

    for (kind, rest, mut tf) in &mut q {
        let idle = bone_idle(*kind, t);
        let overlay = bone_overlay(*kind, cmd, timer, dur, t);
        tf.rotation = rest.rotation * idle * overlay;
        // Keep rest translation — only rotate.
        tf.translation = rest.translation;
    }
}

// ─────────────────────────────────────────────────────────────────────
//  Per-bone gesture math
// ─────────────────────────────────────────────────────────────────────

fn bone_idle(kind: BoneKind, t: f32) -> Quat {
    match kind {
        BoneKind::Antenna => Quat::from_euler(
            EulerRot::YXZ,
            (t * 1.1).sin() * 0.08,
            (t * 2.3).sin() * 0.12,
            (t * 1.7).cos() * 0.06,
        ),
        BoneKind::Spine => Quat::from_rotation_x((t * 1.6).sin() * 0.015),
        BoneKind::Head => Quat::from_rotation_y((t * 0.7).sin() * 0.03),
        _ => Quat::IDENTITY,
    }
}

fn bone_overlay(
    kind: BoneKind,
    cmd: Option<AppyCommand>,
    timer: f32,
    dur: f32,
    t: f32,
) -> Quat {
    let Some(cmd) = cmd else {
        return Quat::IDENTITY;
    };
    let p = if dur > 0.0 {
        (timer / dur).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let env = (p * std::f32::consts::PI).sin(); // 0 -> 1 -> 0

    match cmd {
        AppyCommand::Greet => greet_overlay(kind, timer, env),
        AppyCommand::LookAtUser => look_overlay(kind, env),
        AppyCommand::Glitch => glitch_overlay(kind, env, t),
        AppyCommand::Celebrate => celebrate_overlay(kind, env, t),
        AppyCommand::OpenFolder | AppyCommand::FileIt => point_overlay(kind, env),
    }
}

/// Greeting wave — right arm up + oscillating forearm.
///
/// Prior attempt (X axis) caused the arm to swing INTO the body. Switched
/// to Z axis, which on this rig lifts the arm up-and-out to the side.
/// Forearm wave kept on X (elbow bending plane).
fn greet_overlay(kind: BoneKind, timer: f32, env: f32) -> Quat {
    match kind {
        BoneKind::ShoulderR => {
            // Lift right arm up and out to the side (abduction).
            // Positive Z rotates the bone tip from -Y (hanging) toward +X (out).
            // Add a touch of +X to swing slightly forward (natural wave angle).
            Quat::from_rotation_z(env * 1.4) * Quat::from_rotation_x(env * 0.25)
        }
        BoneKind::ForearmR => {
            // Wave at elbow — oscillate continuously while arm is up.
            // X axis = elbow bend plane.
            let wave = (timer * 8.0).sin() * 0.6 * env;
            Quat::from_rotation_x(wave)
        }
        BoneKind::HandR => {
            // Tiny hand counter-rotation for life.
            let wave = (timer * 8.0).sin() * 0.2 * env;
            Quat::from_rotation_y(wave)
        }
        BoneKind::Head => {
            // Tilt head up toward user.
            Quat::from_rotation_x(-env * 0.15)
        }
        BoneKind::Antenna => {
            // Antenna bounces with excitement.
            Quat::from_rotation_x((timer * 4.0).sin() * 0.25 * env)
        }
        _ => Quat::IDENTITY,
    }
}

fn look_overlay(kind: BoneKind, env: f32) -> Quat {
    match kind {
        BoneKind::Head => Quat::from_rotation_x(-env * 0.25),
        BoneKind::Spine => Quat::from_rotation_x(-env * 0.04),
        _ => Quat::IDENTITY,
    }
}

fn glitch_overlay(kind: BoneKind, env: f32, t: f32) -> Quat {
    match kind {
        BoneKind::Head => Quat::from_rotation_y((t * 26.0).sin() * 0.35 * env),
        BoneKind::Antenna => Quat::from_rotation_y((t * 19.0).sin() * 0.55 * env),
        BoneKind::ShoulderR => Quat::from_rotation_z((t * 22.0).sin() * 0.15 * env),
        BoneKind::ShoulderL => Quat::from_rotation_z((t * 24.0).sin() * 0.15 * env),
        _ => Quat::IDENTITY,
    }
}

fn celebrate_overlay(kind: BoneKind, env: f32, t: f32) -> Quat {
    match kind {
        // Both arms up — use Z axis with signs matching the greet fix.
        // Right shoulder = +Z, left shoulder = -Z (mirrored so both lift out+up).
        BoneKind::ShoulderR => Quat::from_rotation_z(env * 1.5),
        BoneKind::ShoulderL => Quat::from_rotation_z(-env * 1.5),
        BoneKind::ForearmR => Quat::from_rotation_x((t * 6.0).sin() * 0.3 * env),
        BoneKind::ForearmL => Quat::from_rotation_x((t * 6.0).cos() * 0.3 * env),
        BoneKind::Head => Quat::from_rotation_x(-env * 0.18),
        BoneKind::Antenna => Quat::from_rotation_x((t * 8.0).sin() * 0.35 * env),
        _ => Quat::IDENTITY,
    }
}

/// Point toward the folder (to the right side of desk).
fn point_overlay(kind: BoneKind, env: f32) -> Quat {
    match kind {
        BoneKind::ShoulderR => {
            // Raise arm horizontally (Z axis), then forward bias (X) to point at folder.
            Quat::from_rotation_z(env * 1.1) * Quat::from_rotation_x(env * 0.35)
        }
        BoneKind::ForearmR => Quat::from_rotation_x(-env * 0.15),
        BoneKind::Head => Quat::from_rotation_y(-env * 0.25),
        BoneKind::Antenna => {
            // Focused attention — a small forward tip while pointing.
            Quat::from_rotation_x(-env * 0.15)
        }
        _ => Quat::IDENTITY,
    }
}
