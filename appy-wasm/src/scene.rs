//! Desk diorama — procedural geometry so we ship nothing to source.
//!
//! Layout (viewed from the camera):
//!   - Wide cuboid "desk" at y=0
//!   - Computer monitor rear-left (where Appy's artifacts will render)
//!   - Paper folder rear-right (where Appy "files" screenshots)
//!   - Potted plant back-far-right
//!   - Appy + cat front-center on the desk
//!
//! Intentionally low-poly and low-draw: the scene must NEVER compete with
//! the voice pipeline for frame budget.

use bevy::prelude::*;

pub struct ScenePlugin;

impl Plugin for ScenePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_scene);
    }
}

/// Marker: the computer monitor screen (future — artifacts render here).
#[derive(Component)]
pub struct MonitorScreen;

/// Marker: the paper folder (future — "filing" animation target).
#[derive(Component)]
pub struct FilingFolder;

fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // ── Camera + ambient light ──
    // In Bevy 0.18, AmbientLight is a Component on the camera entity.
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 2.2, 4.5).looking_at(Vec3::new(0.0, 0.9, 0.0), Vec3::Y),
        Msaa::Sample4,
        AmbientLight {
            color: Color::srgb(0.65, 0.75, 0.95),
            brightness: 180.0,
            affects_lightmapped_meshes: true,
        },
    ));

    // ── Lighting ──
    // Key: warm directional from above-right, casts shadows.
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(1.0, 0.95, 0.82),
            illuminance: 7_500.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.9, 0.6, 0.0)),
    ));

    // Cool bounce fill (front-left point light, simulates window glow)
    commands.spawn((
        PointLight {
            color: Color::srgb(0.60, 0.75, 0.98),
            intensity: 400_000.0,
            range: 6.0,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-2.2, 1.8, 2.0),
    ));

    // Warm rim from behind-right (edge light on Appy)
    commands.spawn((
        PointLight {
            color: Color::srgb(1.0, 0.78, 0.55),
            intensity: 220_000.0,
            range: 4.5,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(1.8, 1.4, -1.6),
    ));

    // ── Floor (ambient dark for grounding shadows) ──
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(12.0, 0.1, 8.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.08, 0.10, 0.14),
            perceptual_roughness: 0.9,
            ..default()
        })),
        Transform::from_xyz(0.0, -0.55, 0.0),
    ));

    // ── Desk surface ──
    let desk_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.52, 0.38, 0.26), // warm wood
        perceptual_roughness: 0.78,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(6.0, 0.12, 3.0))),
        MeshMaterial3d(desk_mat.clone()),
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));
    // Desk legs (4 thin cuboids)
    for (dx, dz) in [(2.7, 1.2), (-2.7, 1.2), (2.7, -1.2), (-2.7, -1.2)] {
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::new(0.12, 0.9, 0.12))),
            MeshMaterial3d(desk_mat.clone()),
            Transform::from_xyz(dx, -0.45, dz),
        ));
    }

    // ── Computer monitor (rear-left) ──
    let bezel_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.12, 0.13, 0.15),
        perceptual_roughness: 0.4,
        ..default()
    });
    let screen_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.06, 0.10, 0.14),
        emissive: LinearRgba::new(0.08, 0.35, 0.28, 1.0),
        perceptual_roughness: 0.1,
        ..default()
    });
    // Monitor stand
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.5, 0.12, 0.4))),
        MeshMaterial3d(bezel_mat.clone()),
        Transform::from_xyz(-1.8, 0.12, -1.0),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.08, 0.55, 0.08))),
        MeshMaterial3d(bezel_mat.clone()),
        Transform::from_xyz(-1.8, 0.45, -1.05),
    ));
    // Monitor bezel
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(1.8, 1.15, 0.12))),
        MeshMaterial3d(bezel_mat.clone()),
        Transform::from_xyz(-1.8, 1.25, -1.05),
    ));
    // Monitor screen (the thing we'll render to later)
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(1.62, 1.0, 0.02))),
        MeshMaterial3d(screen_mat),
        Transform::from_xyz(-1.8, 1.25, -0.99),
        MonitorScreen,
    ));

    // ── Folder (rear-right, tilted like a manila file) ──
    let folder_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.88, 0.72, 0.38), // manila
        perceptual_roughness: 0.85,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.9, 0.04, 1.2))),
        MeshMaterial3d(folder_mat),
        Transform::from_xyz(1.8, 0.09, -0.6)
            .with_rotation(Quat::from_rotation_y(-0.3)),
        FilingFolder,
    ));

    // ── Potted plant (far-right-back — just a bowl + a few green cuboids) ──
    let pot_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.45, 0.28, 0.22),
        perceptual_roughness: 0.9,
        ..default()
    });
    let leaf_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.18, 0.48, 0.22),
        perceptual_roughness: 0.85,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    let pot_x = 2.4;
    let pot_z = -1.1;
    // Pot (cylinder)
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.22, 0.32))),
        MeshMaterial3d(pot_mat),
        Transform::from_xyz(pot_x, 0.22, pot_z),
    ));
    // Three "leaves" as thin tilted cuboids
    for i in 0..5 {
        let angle = i as f32 * std::f32::consts::TAU / 5.0;
        let tilt = 0.35 + (i as f32 * 0.08);
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::new(0.06, 0.55, 0.18))),
            MeshMaterial3d(leaf_mat.clone()),
            Transform::from_xyz(
                pot_x + angle.cos() * 0.1,
                0.66,
                pot_z + angle.sin() * 0.1,
            )
            .with_rotation(
                Quat::from_rotation_y(angle) * Quat::from_rotation_z(tilt),
            ),
        ));
    }

    // ── Coffee mug (small detail, front-right) ──
    let mug_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.78, 0.28, 0.32),
        perceptual_roughness: 0.5,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.14, 0.22))),
        MeshMaterial3d(mug_mat),
        Transform::from_xyz(1.5, 0.17, 0.7),
    ));

    // ── Keyboard (front-center, between Appy and the user) ──
    let kbd_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.09, 0.09, 0.11),
        perceptual_roughness: 0.55,
        metallic: 0.1,
        ..default()
    });
    let key_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.16, 0.17, 0.20),
        perceptual_roughness: 0.75,
        ..default()
    });
    // Keyboard base slab
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(1.4, 0.045, 0.45))),
        MeshMaterial3d(kbd_mat.clone()),
        Transform::from_xyz(-0.25, 0.083, 1.0),
    ));
    // A suggestion of keys — a 4×10 grid of tiny cuboids on top, no
    // individual labels (too expensive to justify; procedural hint is fine).
    let keys_x0 = -0.25 - 0.58;
    let keys_z0 = 1.0 - 0.16;
    for row in 0..4 {
        for col in 0..10 {
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::new(0.1, 0.015, 0.08))),
                MeshMaterial3d(key_mat.clone()),
                Transform::from_xyz(
                    keys_x0 + col as f32 * 0.115,
                    0.113,
                    keys_z0 + row as f32 * 0.105,
                ),
            ));
        }
    }

    // ── Computer mouse (front-right of keyboard) ──
    // Low dome made from a flattened sphere.
    let mouse_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.11, 0.11, 0.13),
        perceptual_roughness: 0.35,
        metallic: 0.15,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(0.12))),
        MeshMaterial3d(mouse_mat),
        Transform::from_xyz(0.7, 0.11, 1.0).with_scale(Vec3::new(1.0, 0.55, 1.45)),
    ));
    // Mouse cable (thin cylinder leading toward keyboard)
    let cable_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.06, 0.06, 0.08),
        perceptual_roughness: 0.7,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.012, 0.5))),
        MeshMaterial3d(cable_mat),
        Transform::from_xyz(0.5, 0.08, 1.0)
            .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
    ));
}
