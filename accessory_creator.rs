//! Accessory Creator: builds a 3D accessory from a parametric shape (top hat,
//! horns, halo, crown, cat ears, backpack, wings), fits it on a rig with the
//! Accessory Fitter and hands it to the Publish dialog.
//!
//! The panel lives at the top of the Accessory Fitter (Avatar → Accessory).
//! The pieces it reuses are the fitter's `convert_part_to_accessory` (Handle,
//! attachment, AccessoryWeld, preview dummy), the UGC Validation panel and the
//! publish dialog, which uploads the generated mesh before the Model.
//!
//! Geometry is low-poly with flat normals, written as a Roblox binary mesh
//! (`version 4.00`, no bones) by `rustudio_core::mesh::encode_mesh_v4_skinned`
//! and registered as a generated `rbxtemp://rustudio/import/…` asset, the same
//! way imported images and meshes are. Estimates, not Roblox numbers: every
//! dimension below (in studs) was sized by eye against an R15 head
//! (about 2 × 1 × 1) and torso (2 × 2 × 1), and the UVs are a planar
//! projection that only suits flat colours. A textured, UV-unwrapped mesh
//! still needs a modelling tool.

use std::sync::atomic::{AtomicU64, Ordering};

use egui::RichText;
use glam::{Vec2, Vec3};
use rbx_dom_weak::types::{CFrame, Color3, ContentId, Matrix3, Ref, Vector3};
use rbx_dom_weak::InstanceBuilder;

use crate::app::Editor;
use crate::studio_panels::anim_editor::{accessory_slot_index, AvatarToolPanel};

static MESH_SEQ: AtomicU64 = AtomicU64::new(1);

/// The shapes the creator can build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    TopHat,
    Horns,
    Halo,
    Crown,
    CatEars,
    Backpack,
    Wings,
}

impl Shape {
    pub const ALL: [Shape; 7] = [
        Shape::TopHat,
        Shape::Horns,
        Shape::Halo,
        Shape::Crown,
        Shape::CatEars,
        Shape::Backpack,
        Shape::Wings,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Shape::TopHat => "Top hat",
            Shape::Horns => "Horns",
            Shape::Halo => "Halo",
            Shape::Crown => "Crown",
            Shape::CatEars => "Cat ears",
            Shape::Backpack => "Backpack",
            Shape::Wings => "Wings",
        }
    }

    /// The body attachment the accessory is fitted to.
    pub fn attachment(self) -> &'static str {
        match self {
            Shape::Backpack | Shape::Wings => "BodyBackAttachment",
            _ => "HatAttachment",
        }
    }

    /// The geometry and the point of it (in the shape's own space) that sits
    /// on the body attachment.
    pub fn build(self) -> (Soup, Vec3) {
        let mut s = Soup::default();
        let grip = match self {
            Shape::TopHat => {
                // Brim, crown and a slightly wider hat band.
                s.cylinder(Vec3::ZERO, 1.35, 1.35, 0.12, 24);
                s.cylinder(Vec3::new(0.0, 0.12, 0.0), 0.85, 0.85, 1.1, 24);
                s.cylinder(Vec3::new(0.0, 0.12, 0.0), 0.89, 0.89, 0.22, 24);
                Vec3::new(0.0, 0.2, 0.0)
            }
            Shape::Horns => {
                for side in [-1.0f32, 1.0] {
                    s.cone(
                        Vec3::new(0.45 * side, 0.0, 0.0),
                        0.2,
                        0.2,
                        Vec3::new(0.95 * side, 1.0, 0.0),
                        12,
                    );
                }
                Vec3::new(0.0, -0.05, 0.0)
            }
            Shape::Halo => {
                s.torus(Vec3::new(0.0, 0.9, 0.0), 0.8, 0.07, 32, 10);
                Vec3::ZERO
            }
            Shape::Crown => {
                s.cylinder(Vec3::ZERO, 0.62, 0.62, 0.3, 20);
                for i in 0..5 {
                    let a = std::f32::consts::TAU * i as f32 / 5.0;
                    let (x, z) = (0.62 * a.cos(), 0.62 * a.sin());
                    s.cone(Vec3::new(x, 0.3, z), 0.12, 0.12, Vec3::new(x, 0.75, z), 8);
                }
                Vec3::new(0.0, 0.1, 0.0)
            }
            Shape::CatEars => {
                for side in [-1.0f32, 1.0] {
                    s.cone(
                        Vec3::new(0.38 * side, 0.0, 0.0),
                        0.26,
                        0.1,
                        Vec3::new(0.5 * side, 0.7, 0.0),
                        8,
                    );
                }
                Vec3::new(0.0, -0.05, 0.0)
            }
            Shape::Backpack => {
                s.cuboid(Vec3::ZERO, Vec3::new(0.85, 1.0, 0.3));
                s.cuboid(Vec3::new(0.0, -0.45, 0.45), Vec3::new(0.55, 0.45, 0.2));
                s.cuboid(Vec3::new(0.0, 0.9, 0.1), Vec3::new(0.9, 0.12, 0.4));
                // The front face rests on the back of the torso (the
                // character looks down -Z, so its back is +Z).
                Vec3::new(0.0, 0.0, -0.3)
            }
            Shape::Wings => {
                // A convex wing outline in the XY plane, mirrored.
                let wing = [
                    Vec2::new(0.3, 0.9),
                    Vec2::new(2.6, 2.2),
                    Vec2::new(3.2, 1.2),
                    Vec2::new(2.4, -0.2),
                    Vec2::new(0.3, -0.9),
                ];
                s.prism(&wing, 0.1, 0.25);
                let mirrored: Vec<Vec2> = wing.iter().map(|p| Vec2::new(-p.x, p.y)).collect();
                s.prism(&mirrored, 0.1, 0.25);
                Vec3::new(0.0, 0.2, 0.0)
            }
        };
        (s, grip)
    }
}

/// A triangle soup: three positions and three equal normals per triangle.
#[derive(Default, Clone)]
pub struct Soup {
    pub pos: Vec<Vec3>,
    pub nor: Vec<Vec3>,
}

impl Soup {
    /// Adds a triangle wound so that its normal points away from `inside`, a
    /// point inside the (convex) piece it belongs to. Degenerate triangles are
    /// dropped.
    fn tri_away(&mut self, a: Vec3, b: Vec3, c: Vec3, inside: Vec3) {
        let mut n = (b - a).cross(c - a);
        if n.length_squared() < 1e-14 {
            return;
        }
        let (b, c) = if n.dot((a + b + c) / 3.0 - inside) < 0.0 {
            n = -n;
            (c, b)
        } else {
            (b, c)
        };
        let n = n.normalize();
        self.pos.extend([a, b, c]);
        self.nor.extend([n, n, n]);
    }

    fn quad_away(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, inside: Vec3) {
        self.tri_away(a, b, c, inside);
        self.tri_away(a, c, d, inside);
    }

    /// An axis-aligned box.
    pub fn cuboid(&mut self, center: Vec3, half: Vec3) {
        let p = |sx: f32, sy: f32, sz: f32| center + Vec3::new(sx * half.x, sy * half.y, sz * half.z);
        let faces = [
            [p(1.0, -1.0, -1.0), p(1.0, 1.0, -1.0), p(1.0, 1.0, 1.0), p(1.0, -1.0, 1.0)],
            [p(-1.0, -1.0, -1.0), p(-1.0, 1.0, -1.0), p(-1.0, 1.0, 1.0), p(-1.0, -1.0, 1.0)],
            [p(-1.0, 1.0, -1.0), p(1.0, 1.0, -1.0), p(1.0, 1.0, 1.0), p(-1.0, 1.0, 1.0)],
            [p(-1.0, -1.0, -1.0), p(1.0, -1.0, -1.0), p(1.0, -1.0, 1.0), p(-1.0, -1.0, 1.0)],
            [p(-1.0, -1.0, 1.0), p(1.0, -1.0, 1.0), p(1.0, 1.0, 1.0), p(-1.0, 1.0, 1.0)],
            [p(-1.0, -1.0, -1.0), p(1.0, -1.0, -1.0), p(1.0, 1.0, -1.0), p(-1.0, 1.0, -1.0)],
        ];
        for f in faces {
            self.quad_away(f[0], f[1], f[2], f[3], center);
        }
    }

    fn ring(center: Vec3, rx: f32, rz: f32, segs: usize, i: usize) -> Vec3 {
        let t = std::f32::consts::TAU * (i % segs) as f32 / segs as f32;
        center + Vec3::new(rx * t.cos(), 0.0, rz * t.sin())
    }

    /// An upright (Y axis) cylinder, elliptical when `rx != rz`, standing on
    /// `base`.
    pub fn cylinder(&mut self, base: Vec3, rx: f32, rz: f32, height: f32, segs: usize) {
        let up = Vec3::new(0.0, height, 0.0);
        let inside = base + up * 0.5;
        for i in 0..segs {
            let (a, b) = (Self::ring(base, rx, rz, segs, i), Self::ring(base, rx, rz, segs, i + 1));
            self.quad_away(a, b, b + up, a + up, inside);
            self.tri_away(base, a, b, inside);
            self.tri_away(base + up, a + up, b + up, inside);
        }
    }

    /// A cone standing on `base` (a ring in the XZ plane) with its tip at
    /// `apex`, which may lean away from the axis.
    pub fn cone(&mut self, base: Vec3, rx: f32, rz: f32, apex: Vec3, segs: usize) {
        let inside = base + (apex - base) * 0.25;
        for i in 0..segs {
            let (a, b) = (Self::ring(base, rx, rz, segs, i), Self::ring(base, rx, rz, segs, i + 1));
            self.tri_away(a, b, apex, inside);
            self.tri_away(base, a, b, inside);
        }
    }

    /// A horizontal ring (torus around the Y axis).
    pub fn torus(&mut self, center: Vec3, major: f32, minor: f32, major_segs: usize, minor_segs: usize) {
        let point = |i: usize, j: usize| {
            let u = std::f32::consts::TAU * (i % major_segs) as f32 / major_segs as f32;
            let v = std::f32::consts::TAU * (j % minor_segs) as f32 / minor_segs as f32;
            let r = major + minor * v.cos();
            center + Vec3::new(r * u.cos(), minor * v.sin(), r * u.sin())
        };
        for i in 0..major_segs {
            let um = std::f32::consts::TAU * (i as f32 + 0.5) / major_segs as f32;
            let tube_center = center + Vec3::new(major * um.cos(), 0.0, major * um.sin());
            for j in 0..minor_segs {
                self.quad_away(
                    point(i, j),
                    point(i + 1, j),
                    point(i + 1, j + 1),
                    point(i, j + 1),
                    tube_center,
                );
            }
        }
    }

    /// A convex polygon in the XY plane extruded from `z0` to `z1`.
    pub fn prism(&mut self, poly: &[Vec2], z0: f32, z1: f32) {
        if poly.len() < 3 {
            return;
        }
        let n = poly.len();
        let c2 = poly.iter().copied().sum::<Vec2>() / n as f32;
        let inside = Vec3::new(c2.x, c2.y, (z0 + z1) * 0.5);
        let at = |i: usize, z: f32| Vec3::new(poly[i % n].x, poly[i % n].y, z);
        for i in 0..n {
            self.quad_away(at(i, z0), at(i + 1, z0), at(i + 1, z1), at(i, z1), inside);
        }
        for i in 1..n - 1 {
            self.tri_away(at(0, z0), at(i, z0), at(i + 1, z0), inside);
            self.tri_away(at(0, z1), at(i, z1), at(i + 1, z1), inside);
        }
    }
}

/// A finished mesh, ready to encode: centred on its bounding box (Roblox
/// centres a MeshPart's mesh there), with the grip point in the same space.
pub struct BuiltMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    /// The bounding box, which is also the MeshPart's natural Size.
    pub size: Vec3,
    pub grip: Vec3,
}

pub fn finish(soup: Soup, grip: Vec3, scale: f32) -> BuiltMesh {
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);
    for p in &soup.pos {
        let q = *p * scale;
        min = min.min(q);
        max = max.max(q);
    }
    if soup.pos.is_empty() {
        min = Vec3::ZERO;
        max = Vec3::ZERO;
    }
    let center = (min + max) * 0.5;
    let size = (max - min).max(Vec3::splat(0.05));
    let positions: Vec<Vec3> = soup.pos.iter().map(|p| *p * scale - center).collect();
    // Planar projection onto the front view; (0, 0) is the image's top-left.
    let uvs = soup
        .pos
        .iter()
        .map(|p| {
            let q = *p * scale;
            Vec2::new((q.x - min.x) / size.x, 1.0 - (q.y - min.y) / size.y)
        })
        .collect();
    BuiltMesh { positions, normals: soup.nor, uvs, size, grip: grip * scale - center }
}

/// The creator panel's state (a field of the editor).
pub struct AccessoryCreator {
    pub shape: Shape,
    pub scale: f32,
    pub color: [f32; 3],
    pub name: String,
    /// The accessory made last, for Check / Publish.
    pub last: Option<Ref>,
    pub status: String,
}

impl Default for AccessoryCreator {
    fn default() -> Self {
        Self {
            shape: Shape::TopHat,
            scale: 1.0,
            color: [0.64, 0.30, 0.85],
            name: String::new(),
            last: None,
            status: String::new(),
        }
    }
}

fn mesh_asset_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // Unique across sessions: the id is also the file name of the disk cache.
    format!(
        "rbxtemp://rustudio/import/accessory/{nanos:x}-{}.mesh",
        MESH_SEQ.fetch_add(1, Ordering::Relaxed)
    )
}

impl Editor {
    /// The "Create a 3D accessory" section at the top of the Accessory Fitter.
    pub(crate) fn accessory_creator_ui(&mut self, ui: &mut egui::Ui) {
        let mut create = false;
        let mut validate = false;
        let mut publish = false;
        let last = self.accessory_creator.last.filter(|&r| self.game.doc.exists(r));
        egui::CollapsingHeader::new(RichText::new("Create a 3D accessory").strong())
            .id_salt("accessory_creator")
            .default_open(true)
            .show(ui, |ui| {
                let c = &mut self.accessory_creator;
                ui.horizontal(|ui| {
                    ui.label("Shape:");
                    egui::ComboBox::from_id_salt("accessory_creator_shape")
                        .selected_text(c.shape.label())
                        .show_ui(ui, |ui| {
                            for s in Shape::ALL {
                                ui.selectable_value(&mut c.shape, s, s.label());
                            }
                        });
                });
                ui.horizontal(|ui| {
                    ui.label("Size:");
                    ui.add(egui::Slider::new(&mut c.scale, 0.5..=2.0).text("×"));
                });
                ui.horizontal(|ui| {
                    ui.label("Color:");
                    ui.color_edit_button_rgb(&mut c.color);
                });
                ui.horizontal(|ui| {
                    ui.label("Name:");
                    ui.add(egui::TextEdit::singleline(&mut c.name).hint_text(c.shape.label()));
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Create & fit on rig").clicked() {
                        create = true;
                    }
                    if ui.add_enabled(last.is_some(), egui::Button::new("Check UGC rules")).clicked() {
                        validate = true;
                    }
                    if ui.add_enabled(last.is_some(), egui::Button::new("Publish to Roblox…")).clicked() {
                        publish = true;
                    }
                });
                if !c.status.is_empty() {
                    ui.label(RichText::new(&c.status).weak());
                }
            });
        ui.separator();

        if create {
            self.create_accessory_from_creator();
        }
        if validate {
            if let Some(acc) = last {
                self.game.doc.selection = vec![acc];
                let panel = AvatarToolPanel::UgcValidation;
                if !self.is_avatar_tool_open(panel) {
                    self.toggle_avatar_tool_panel(panel);
                }
            }
        }
        if publish {
            if let Some(acc) = last {
                let name = self
                    .game
                    .doc
                    .dom
                    .get_by_ref(acc)
                    .map(|i| i.name.clone())
                    .unwrap_or_else(|| "Accessory".into());
                self.open_publish_dialog("Model", vec![acc], name);
            }
        }
    }

    fn create_accessory_from_creator(&mut self) {
        let (shape, scale, color, typed) = {
            let c = &self.accessory_creator;
            (c.shape, c.scale, c.color, c.name.trim().to_string())
        };
        let (soup, grip) = shape.build();
        if soup.pos.is_empty() {
            self.error("The accessory shape produced no geometry");
            return;
        }
        let m = finish(soup, grip, scale);
        let bytes = rustudio_core::mesh::encode_mesh_v4_skinned(&m.positions, &m.normals, &m.uvs, None, &[], &[]);
        let id = mesh_asset_id();
        rustudio_core::assets::register_generated(&id, bytes);

        let name = if typed.is_empty() { shape.label().to_string() } else { typed };
        let attachment = shape.attachment();
        let slot = accessory_slot_index(attachment).unwrap_or(0);
        let pos = self.game.cam.pos + self.game.cam.forward() * 10.0;
        let parent = self.game.doc.default_parent();
        // The Handle's own attachment carries the grip offset: the fitter
        // reuses an attachment with the slot's name instead of making one at
        // the part's centre.
        let part = self.game.doc.insert(
            parent,
            InstanceBuilder::new("MeshPart")
                .with_name(name.clone())
                .with_property("Size", Vector3::new(m.size.x, m.size.y, m.size.z))
                .with_property(
                    "CFrame",
                    CFrame::new(
                        Vector3::new(pos.x, pos.y.max(m.size.y * 0.5 + 0.5), pos.z),
                        Matrix3::identity(),
                    ),
                )
                .with_property("Color", Color3::new(color[0], color[1], color[2]))
                .with_property("MeshId", ContentId::from(id.as_str()))
                .with_child(
                    InstanceBuilder::new("Attachment").with_name(attachment).with_property(
                        "CFrame",
                        CFrame::new(Vector3::new(m.grip.x, m.grip.y, m.grip.z), Matrix3::identity()),
                    ),
                ),
        );
        match self.convert_part_to_accessory(part, slot, false) {
            Some(acc) => {
                self.accessory_creator.last = Some(acc);
                self.accessory_creator.status = format!(
                    "Created '{name}' on {attachment}. Fine-tune it with the gizmo, check the UGC rules, then publish."
                );
                self.info(format!("Created accessory '{name}' ({} triangles)", m.positions.len() / 3));
            }
            None => self.error("Could not fit the accessory on a rig"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuboid_normals_point_outward() {
        let mut s = Soup::default();
        s.cuboid(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, 1.0, 1.5));
        assert_eq!(s.pos.len(), 36);
        for t in 0..s.pos.len() / 3 {
            let (a, b, c) = (s.pos[t * 3], s.pos[t * 3 + 1], s.pos[t * 3 + 2]);
            let n = (b - a).cross(c - a).normalize();
            assert!(n.dot(s.nor[t * 3]) > 0.999, "stored normal follows the winding");
            assert!(n.dot((a + b + c) / 3.0 - Vec3::new(1.0, 2.0, 3.0)) > 0.0, "triangle {t} faces inward");
        }
    }

    #[test]
    fn every_shape_builds_a_mesh_roblox_can_read() {
        for shape in Shape::ALL {
            let (soup, grip) = shape.build();
            assert!(soup.pos.len() >= 36 && soup.pos.len() % 3 == 0, "{shape:?}");
            assert_eq!(soup.pos.len(), soup.nor.len());
            let m = finish(soup, grip, 1.0);
            assert_eq!(m.positions.len(), m.uvs.len());
            assert!(m.positions.iter().all(|p| p.is_finite()), "{shape:?}");
            assert!(m.size.min_element() >= 0.05, "{shape:?}");
            assert!(m.uvs.iter().all(|u| (-1e-4..=1.0001).contains(&u.x) && (-1e-4..=1.0001).contains(&u.y)));
            let bytes = rustudio_core::mesh::encode_mesh_v4_skinned(&m.positions, &m.normals, &m.uvs, None, &[], &[]);
            let parsed = rustudio_core::mesh::parse(&bytes).expect("encoded mesh parses");
            assert_eq!(parsed.positions.len(), m.positions.len(), "{shape:?}");
        }
    }

    #[test]
    fn finish_centres_the_mesh_on_its_bounding_box() {
        let mut s = Soup::default();
        s.cuboid(Vec3::new(5.0, 5.0, 5.0), Vec3::splat(1.0));
        let m = finish(s, Vec3::new(5.0, 4.0, 5.0), 2.0);
        let min = m.positions.iter().copied().fold(Vec3::splat(f32::MAX), Vec3::min);
        let max = m.positions.iter().copied().fold(Vec3::splat(f32::MIN), Vec3::max);
        assert!((min + max).length() < 1e-4);
        assert!((m.size - Vec3::splat(4.0)).length() < 1e-4);
        assert!((m.grip - Vec3::new(0.0, -2.0, 0.0)).length() < 1e-4);
    }
}
