import os
import sys

import folder_paths

from .imageloading import archives_in, numbered_picture
from .viewloading import VIEW_NAMES, framed_views, numbered_views, premultiplied_image
from .naming import folder_inside, safe_name
from .palettequantization import quantized, palette_of
from .vox import write_vox, single_color_palette
from .voxcollection import write_collection
from .voxelpainting import VIEWS, Picture, hunyuan_occupancy, painted_voxels, views_of
from .meshvoxelization import textured_mesh_voxels
from .partviews import (DEFAULT_DIRECTIVES, DEFAULT_FRONT_PROMPT, DEFAULT_GUIDED_VIEW_PROMPT, DEFAULT_VIEW_PROMPT,
                        GPT_IMAGE_NODE, MODELS, QUALITIES, SIZES, TRIPO_VIEWS, VIEW_DESCRIPTIONS, checked_settings,
                        front_node, guided_views_graph, isolated_parts_graph, next_run_folder, numbered_images, part_views_graph,
                        part_of, parts_of, picked, png_of, view_path, views_of as part_views_of, write_zip)
from .voxelextraction import (voxel_points, rotated_to_z_up, rotated_to_z_up_in_grid, fitted, size_of,
                              grid_resolution_of, placed_in_grid, grid_size_of, with_filled_interior)


UP_AXIS_TOOLTIP = (
    "Up axis of the incoming voxels. Texture voxels and Pixal3D structures are y-up, "
    "TRELLIS.2 structures are z-up. MagicaVoxel is z-up."
)


MAXIMUM_INDEX = 99999
PLACEMENT_TOOLTIP = (
    "fit: the model is cropped to its own bounds. grid: the model keeps its place in TRELLIS's grid "
    "and every model is the same size, so frames of an animation line up."
)
FILL_INTERIOR_TOOLTIP = (
    "TRELLIS only makes the surface. Fills the space enclosed by it with the color of the nearest surface voxel."
)


def voxel_options():
    return {
        "up_axis": (["y", "z"], {"tooltip": UP_AXIS_TOOLTIP}),
        "maximum_size": ("INT", {"default": 64, "min": 1, "max": 256,
                                 "tooltip": "Voxels along the longest axis, larger inputs are downsampled."}),
        "colors": ("INT", {"default": 64, "min": 1, "max": 255,
                           "tooltip": "Palette size the base colors are quantized to."}),
        "fallback_color": ("STRING", {"default": "#b4b4b4",
                                      "tooltip": "Color for voxels without colors, such as structures."}),
        "threshold": ("FLOAT", {"default": 0.5, "min": -100.0, "max": 100.0, "step": 0.01,
                                "tooltip": "Dense grids keep cells above this value."}),
        "batch_index": ("INT", {"default": 0, "min": 0, "max": 63}),
    }


def placement_option():
    return {"placement": (["fit", "grid"], {"tooltip": PLACEMENT_TOOLTIP}),
            "fill_interior": ("BOOLEAN", {"default": True, "tooltip": FILL_INTERIOR_TOOLTIP})}


def fitted_cells(voxel, up_axis, maximum_size, threshold, batch_index):
    coordinates, base_colors = voxel_points(voxel, batch_index, threshold)
    oriented = rotated_to_z_up(coordinates) if up_axis == "y" else coordinates
    cells, cell_colors = fitted(oriented, base_colors, maximum_size)
    return cells, cell_colors, size_of(cells)


def grid_cells(voxel, up_axis, maximum_size, threshold, batch_index):
    coordinates, base_colors = voxel_points(voxel, batch_index, threshold)
    resolution = grid_resolution_of(voxel)
    oriented = rotated_to_z_up_in_grid(coordinates, resolution) if up_axis == "y" else coordinates
    cells, cell_colors = placed_in_grid(oriented, base_colors, maximum_size, resolution)
    return cells, cell_colors, grid_size_of(maximum_size, resolution)


def voxel_cells(voxel, up_axis, maximum_size, threshold, batch_index, placement="fit"):
    """Cells, their averaged colors, and the model size."""
    cells_of = grid_cells if placement == "grid" else fitted_cells
    return cells_of(voxel, up_axis, maximum_size, threshold, batch_index)


def saved_file_of(path):
    """What ComfyUI's `/view` needs to serve a file of the output directory."""
    output_directory = os.path.realpath(folder_paths.get_output_directory())
    subfolder = os.path.relpath(os.path.dirname(os.path.realpath(path)), output_directory)
    subfolder = "" if subfolder == "." else subfolder.replace(os.sep, "/")
    return {"filename": os.path.basename(path), "subfolder": subfolder, "type": "output"}


def next_output_file(filename_prefix):
    output_directory = folder_paths.get_output_directory()
    folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, output_directory)
    vox_filename = f"{filename}_{counter:05}_.vox"
    return os.path.join(folder, vox_filename), {"filename": vox_filename, "subfolder": subfolder, "type": "output"}


def palette_and_indices(cell_colors, color_count, fallback_color):
    if cell_colors is None:
        return single_color_palette(fallback_color), None
    centers, indices = quantized(cell_colors, color_count)
    return palette_of(centers), indices


def saved_voxels(cells, indices, size, fill_interior):
    if fill_interior:
        cells, indices = with_filled_interior(cells, indices, size)
    return cells, vox_voxels(cells, indices)


def vox_voxels(cells, indices):
    positions = cells.tolist()
    if indices is None:
        return [(*position, 1) for position in positions]
    return [(*position, index + 1) for position, index in zip(positions, indices.tolist())]


class SaveVoxelsAsVox:
    CATEGORY = "vexel"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voxel": ("VOXEL",),
                "filename_prefix": ("STRING", {"default": "vox/trellis"}),
                **voxel_options(),
            },
            "optional": placement_option(),
        }

    def save(self, voxel, filename_prefix, up_axis, maximum_size, colors, fallback_color, threshold, batch_index,
             placement="fit", fill_interior=True):
        cells, cell_colors, size = voxel_cells(voxel, up_axis, maximum_size, threshold, batch_index, placement)
        palette, indices = palette_and_indices(cell_colors, colors, fallback_color)
        cells, voxels = saved_voxels(cells, indices, size, fill_interior)
        path, vox_file = next_output_file(filename_prefix)
        write_vox(path, size, voxels, palette)
        summary = f"{cells.shape[0]} voxels, size {size}, {len(palette)} colors, saved to {path}"
        print(f"[SaveVoxelsAsVox] {summary}")
        return {"ui": {"text": [summary], "vox_files": [vox_file]}}


def next_model_name(models_folder):
    number = len(os.listdir(models_folder)) + 1
    while os.path.exists(os.path.join(models_folder, f"{number:03}.vox")):
        number += 1
    return f"{number:03}"


def collection_paths(collection):
    output_directory = folder_paths.get_output_directory()
    models_folder = folder_inside(output_directory, collection)
    if models_folder == os.path.realpath(output_directory):
        raise ValueError("the collection needs a name, such as vox/characters")
    return models_folder, models_folder + ".vox"


class SaveVoxelsToVoxCollection:
    """Adds one model per run to a collection folder and rewrites the collection's
    multi-model .vox from every model in it, with one palette shared by all."""

    CATEGORY = "vexel"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voxel": ("VOXEL",),
                "name": ("STRING", {"default": "", "tooltip": (
                    "Model name, wire Load Numbered Image's name here. A model with the same name is "
                    "replaced, an empty name numbers the model after the ones in the collection.")}),
                "collection": ("STRING", {"default": "vox/collection", "tooltip": (
                    "Saves each model to <collection>/<name>.vox and all of them to <collection>.vox, "
                    "inside ComfyUI's output directory.")}),
                **voxel_options(),
                "spacing": ("INT", {"default": 8, "min": 0, "max": 256,
                                    "tooltip": "Empty voxels between models in the multi-model file."}),
            },
            "optional": placement_option(),
        }

    def save(self, voxel, name, collection, up_axis, maximum_size, colors, fallback_color, threshold,
             batch_index, spacing, placement="fit", fill_interior=True):
        models_folder, collection_path = collection_paths(collection)
        os.makedirs(models_folder, exist_ok=True)
        model_name = safe_name(name, next_model_name(models_folder))
        cells, cell_colors, size = voxel_cells(voxel, up_axis, maximum_size, threshold, batch_index, placement)
        palette, indices = palette_and_indices(cell_colors, colors, fallback_color)
        cells, voxels = saved_voxels(cells, indices, size, fill_interior)
        write_vox(os.path.join(models_folder, f"{model_name}.vox"), size, voxels, palette)
        models, shared_palette = write_collection(models_folder, collection_path, colors, spacing)
        summary = (f"{model_name}: {cells.shape[0]} voxels, size {size}. "
                   f"{collection_path} holds {len(models)} models sharing {len(shared_palette)} colors")
        print(f"[SaveVoxelsToVoxCollection] {summary}")
        return {"ui": {"text": [summary], "vox_files": [saved_file_of(collection_path)]}}


def archive_path_of(archive):
    return folder_inside(folder_paths.get_input_directory(), archive)


class LoadNumberedImage:
    """One picture of a zip per run, in the order of the numbers their names end in
    (`hero-1.png`, `hero-2.png`, ... `hero-10.png`). With `whole_zip` the frontend queues
    the next picture after each run until the zip is done."""

    CATEGORY = "vexel"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT", "BOOLEAN")
    RETURN_NAMES = ("image", "foreground", "name", "count", "remove_background")
    OUTPUT_TOOLTIPS = (
        "The picture, on black where it is transparent.",
        "1 on the subject, like Remove Background's mask: the picture's alpha, or all of it without alpha.",
        "The number the picture's name ends in.",
        "How many numbered pictures the zip holds.",
        "True when the picture has no alpha, so its background still has to be removed.",
    )
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "zip": (archives_in(folder_paths.get_input_directory()), {
                    "tooltip": "Zip of pictures named <anything>-<number>.png, in ComfyUI's input directory."}),
                "index": ("INT", {"default": 0, "min": 0, "max": MAXIMUM_INDEX, "control_after_generate": True,
                                  "tooltip": "Which picture, counting from 0 in the order of their numbers."}),
                "whole_zip": ("BOOLEAN", {"default": True, "tooltip": (
                    "Queue the next picture after each run, until the zip is done. "
                    "Off, each Run does one picture.")}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, zip, index, whole_zip):
        archive_path = archive_path_of(zip)
        return os.path.getmtime(archive_path) if os.path.isfile(archive_path) else zip

    def load(self, zip, index, whole_zip):
        image, foreground, remove_background, number, count, entry = numbered_picture(archive_path_of(zip), index)
        print(f"[LoadNumberedImage] {index + 1}/{count} {zip}: {entry}")
        picture = {"index": index, "count": count, "whole_zip": whole_zip}
        return {"ui": {"picture": [picture]}, "result": (image, foreground, number, count, remove_background)}


class LoadNumberedViews:
    """One frame of a zip per run, every view of it framed for Pixal3D Multi-View Conditioning.
    Pictures are named `<anything>-<number>.png` with `front`, `left`, `back` or `right` in their
    name or folder, and every frame has the same views."""

    CATEGORY = "vexel"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING", "INT")
    RETURN_NAMES = (*VIEW_NAMES, "name", "count")
    OUTPUT_TOOLTIPS = (
        *(f"The {view} view on black, framed like every other view and frame; nothing when the zip has none."
          for view in VIEW_NAMES),
        "The frame's number.",
        "How many frames the zip holds.",
    )
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "zip": (archives_in(folder_paths.get_input_directory()), {
                    "tooltip": "Zip of pictures named <anything>-<view>-<number>.png, or in front/left/back/right "
                               "folders, in ComfyUI's input directory."}),
                "index": ("INT", {"default": 0, "min": 0, "max": MAXIMUM_INDEX, "control_after_generate": True,
                                  "tooltip": "Which frame, counting from 0 in the order of their numbers."}),
                "whole_zip": ("BOOLEAN", {"default": True, "tooltip": (
                    "Queue the next frame after each run, until the zip is done. "
                    "Off, each Run does one frame.")}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, zip, index, whole_zip):
        archive_path = archive_path_of(zip)
        return os.path.getmtime(archive_path) if os.path.isfile(archive_path) else zip

    def load(self, zip, index, whole_zip):
        views, number, count = numbered_views(archive_path_of(zip), index)
        print(f"[LoadNumberedViews] {index + 1}/{count} {zip}: frame {number}, {', '.join(views)}")
        picture = {"index": index, "count": count, "whole_zip": whole_zip}
        images = tuple(views.get(view) for view in VIEW_NAMES)
        return {"ui": {"picture": [picture]}, "result": (*images, number, count)}


class FrameFrontAndSideViews:
    CATEGORY = "vexel"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("front", "left", "right", "back")
    OUTPUT_TOOLTIPS = (
        "The front view on the background, framed for Pixal3D Multi-View Conditioning.",
        "The side view when the subject faces left in it, nothing otherwise.",
        "The side view when the subject faces right in it, nothing otherwise.",
        "The back view, nothing when no back picture is connected.",
    )
    FUNCTION = "frame"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "front": ("IMAGE", {"tooltip": "The subject facing the camera."}),
                "front_mask": ("MASK", {"tooltip": "Load Image's mask of the front picture, from its alpha."}),
                "side": ("IMAGE", {"tooltip": "The subject in profile, at the same pixel scale as the front."}),
                "side_mask": ("MASK", {"tooltip": "Load Image's mask of the side picture, from its alpha."}),
                "side_faces": (["left", "right"], {
                    "tooltip": "Which way the subject faces in the side picture, choosing Pixal3D's left or right view."}),
            },
            "optional": {
                "back": ("IMAGE", {"tooltip": "The subject from behind, at the same pixel scale as the front."}),
                "back_mask": ("MASK", {"tooltip": "Load Image's mask of the back picture, from its alpha."}),
                "background": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": (
                    "Gray level behind the subject: 0 is black, as Pixal3D and Hunyuan3D shapes want, "
                    "Hunyuan3D's delight model wants about 0.8.")}),
            },
        }

    def frame(self, front, front_mask, side, side_mask, side_faces, back=None, back_mask=None, background=0.0):
        pictures = {"front": (front, front_mask), "side": (side, side_mask)}
        if back is not None:
            pictures["back"] = (back, back_mask)
        views = framed_views(pictures, background)
        print(f"[FrameFrontAndSideViews] {views['front'].shape[1]}px square, {', '.join(views)}, "
              f"side facing {side_faces}")
        left = views["side"] if side_faces == "left" else None
        right = views["side"] if side_faces == "right" else None
        return views["front"], left, right, views.get("back")


class FrameFrontView:
    CATEGORY = "vexel"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("front",)
    OUTPUT_TOOLTIPS = ("The front view on the background, framed square for Hunyuan3D.",)
    FUNCTION = "frame"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "front": ("IMAGE", {"tooltip": "The subject facing the camera, with its background in alpha."}),
                "background": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": (
                    "Gray level behind the subject: 0 is black, as Hunyuan3D shapes want, "
                    "Hunyuan3D's delight model wants about 0.8.")}),
            },
            "optional": {
                "front_mask": ("MASK", {"tooltip": (
                    "Load Image's mask of the front picture. Without it, the picture's own alpha is used.")}),
            },
        }

    def frame(self, front, background, front_mask=None):
        if front_mask is None and front.shape[-1] >= 4:
            front_mask = 1.0 - front[..., 3]
        framed = framed_views({"front": (front, front_mask)}, background)["front"]
        print(f"[FrameFrontView] {framed.shape[1]}px square on {background}")
        return (framed,)


class PaintVoxelsFromViews:
    CATEGORY = "vexel"
    RETURN_TYPES = ("VOXEL",)
    FUNCTION = "paint"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voxel": ("VOXEL", {"tooltip": "Hunyuan3D voxels, from VAEDecodeHunyuan3D."}),
                "threshold": ("FLOAT", {"default": 0.6, "min": -1.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "Hunyuan3D cells above this value are solid."}),
            },
            "optional": {
                "front": ("IMAGE", {"tooltip": "The subject from the front."}),
                "front_mask": ("MASK",),
                "left": ("IMAGE", {"tooltip": (
                    "The subject's left side, facing left in the picture. Without a right picture, it also "
                    "paints the right side, mirrored.")}),
                "left_mask": ("MASK",),
                "right": ("IMAGE", {"tooltip": (
                    "The subject's right side, facing right in the picture. Without a left picture, it also "
                    "paints the left side, mirrored.")}),
                "right_mask": ("MASK",),
                "back": ("IMAGE", {"tooltip": "The subject from behind, its left on the left of the picture."}),
                "back_mask": ("MASK",),
                "top": ("IMAGE", {"tooltip": (
                    "The subject from above, its front at the bottom of the picture and its left on the right.")}),
                "top_mask": ("MASK",),
                "bottom": ("IMAGE", {"tooltip": (
                    "The subject from below, its front at the top of the picture and its left on the right.")}),
                "bottom_mask": ("MASK",),
            },
        }

    def paint(self, voxel, threshold, **inputs):
        def picture(view):
            image = inputs.get(view)
            if image is None:
                return None
            return Picture(*premultiplied_image(image, inputs.get(f"{view}_mask"), view))
        pictures = views_of(**{view: picture(view) for view in VIEWS})
        painted = painted_voxels(hunyuan_occupancy(voxel, threshold), pictures)
        print(f"[PaintVoxelsFromViews] {painted.data.shape[0]} surface voxels painted from {', '.join(pictures)}")
        return (painted,)


class VoxelizeTexturedMesh:
    CATEGORY = "vexel"
    RETURN_TYPES = ("VOXEL",)
    FUNCTION = "voxelize"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trimesh": ("TRIMESH", {"tooltip": "The textured mesh from Hunyuan3DWrapper's Hy3DApplyTexture."}),
                "resolution": ("INT", {"default": 256, "min": 16, "max": 1024, "tooltip": (
                    "Voxels along the mesh's longest axis. Keep it above Save Voxel Model's maximum_size: "
                    "saving averages these into the final voxels.")}),
                "samples_per_voxel": ("INT", {"default": 8, "min": 1, "max": 64, "advanced": True, "tooltip": (
                    "Texture samples taken per voxel of surface, averaged into its color.")}),
            },
        }

    def voxelize(self, trimesh, resolution, samples_per_voxel):
        voxels = textured_mesh_voxels(trimesh, resolution, samples_per_voxel)
        print(f"[VoxelizeTexturedMesh] {voxels.data.shape[0]} surface voxels at resolution {resolution}")
        return (voxels,)


def require_gpt_image_node():
    comfy_nodes = sys.modules.get("nodes")
    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None)
    if mappings is not None and GPT_IMAGE_NODE not in mappings:
        raise ValueError(f"ComfyUI's {GPT_IMAGE_NODE} node is missing, update ComfyUI and enable its API nodes")


def gpt_image_options():
    return {
        "model": (list(MODELS), {"default": MODELS[0], "tooltip": (
            "GPT Image models that return a transparent background.")}),
        "quality": (list(QUALITIES), {"default": "medium", "tooltip": (
            "Affects cost and time. gpt-image-1.5 goes up to high.")}),
        "size": (list(SIZES), {"default": "1024x1024", "tooltip": (
            "Each picture's size. gpt-image-1.5 goes up to 1536 pixels.")}),
    }


class GeneratePartViews:
    CATEGORY = "vexel"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        def view_toggle(view, default):
            return ("BOOLEAN", {"default": default, "tooltip": f"Also draw each part {VIEW_DESCRIPTIONS[view]}."})
        return {
            "required": {
                "concept": ("IMAGE", {"tooltip": "The concept art the parts are taken from."}),
                "parts": ("STRING", {"multiline": True, "default": "", "tooltip": (
                    "One part per line, as `name` or `name: description`. The name names its folder and pictures, "
                    "the description tells GPT Image which part of the concept art it is.")}),
                "directives": ("STRING", {"multiline": True, "default": DEFAULT_DIRECTIVES, "tooltip": (
                    "Rules added to every picture's prompt. {part}, {description} and {view} are replaced.")}),
                "front_prompt": ("STRING", {"multiline": True, "default": DEFAULT_FRONT_PROMPT, "tooltip": (
                    "Draws each part's front from the concept art.")}),
                "view_prompt": ("STRING", {"multiline": True, "default": DEFAULT_VIEW_PROMPT, "tooltip": (
                    "Draws each other view from the part's front and the concept art.")}),
                "back": view_toggle("back", True),
                "left": view_toggle("left", True),
                "right": view_toggle("right", True),
                "top": view_toggle("top", True),
                "bottom": view_toggle("bottom", False),
                **gpt_image_options(),
                "name": ("STRING", {"default": "part-views", "tooltip": (
                    "Saved as output/<name>_<number>.zip, with a <part> folder of <part>-<view>.png pictures, "
                    "and the same pictures in output/<name>_<number>/.")}),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    def generate(self, concept, parts, directives, front_prompt, view_prompt, back, left, right, top, bottom, model,
                 quality, size, name, dynprompt=None, unique_id=None):
        from comfy_execution.graph_utils import GraphBuilder
        require_gpt_image_node()
        settings = checked_settings(model, quality, size)
        part_list = parts_of(parts)
        views = part_views_of({"back": back, "left": left, "right": right, "top": top, "bottom": bottom})
        concept_link = dynprompt.get_node(unique_id)["inputs"]["concept"]
        folder = next_run_folder(folder_paths.get_output_directory(), safe_name(name, "part-views"))
        builder = GraphBuilder()
        part_views_graph(builder, concept_link, part_list, views, (directives, front_prompt, view_prompt), settings,
                         folder)
        print(f"[GeneratePartViews] {len(part_list)} parts, {len(views)} views each, into {folder}.zip")
        return {"result": (), "expand": builder.finalize()}


class SavePartView:
    CATEGORY = "vexel"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("zip_path",)
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "folder": ("STRING", {"default": "part-views", "tooltip": (
                    "Inside the output directory; the zip of its pictures is saved next to it.")}),
                "part": ("STRING", {"default": "part"}),
                "view": (list(VIEW_DESCRIPTIONS), {"default": "front"}),
            },
            "optional": {
                "previous": ("STRING", {"forceInput": True, "tooltip": "Saves after the view that made this path."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **inputs):
        return float("nan")

    def save(self, image, folder, part, view, previous=None):
        output_directory = folder_paths.get_output_directory()
        run_folder = folder_inside(output_directory, folder)
        path = view_path(run_folder, safe_name(part, "part"), view)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as file:
            file.write(png_of(image))
        zip_path = f"{run_folder}.zip"
        write_zip(run_folder, zip_path)
        summary = f"{os.path.basename(path)} saved into {zip_path}"
        print(f"[SavePartView] {summary}")
        return {"ui": {"text": [summary], "vox_files": [saved_file_of(zip_path)]}, "result": (zip_path,)}


class IsolateParts:
    CATEGORY = "vexel"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("front", "part", "folder")
    OUTPUT_IS_LIST = (True, True, False)
    OUTPUT_TOOLTIPS = (
        "Each part's front, one after another: nodes it is connected to run once per part.",
        "Each part's name, in the same order.",
        "The folder of this run, output/<name>_<number>.",
    )
    FUNCTION = "isolate"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "concept": ("IMAGE", {"tooltip": "The concept art the parts are taken from."}),
                "parts": ("STRING", {"multiline": True, "default": "", "tooltip": (
                    "One part per line, as `name` or `name: description`. The name names its folder and pictures, "
                    "the description tells GPT Image which part of the concept art it is.")}),
                "directives": ("STRING", {"multiline": True, "default": DEFAULT_DIRECTIVES, "tooltip": (
                    "Rules added to every front's prompt. {part}, {description} and {view} are replaced.")}),
                "front_prompt": ("STRING", {"multiline": True, "default": DEFAULT_FRONT_PROMPT, "tooltip": (
                    "Draws each part's front from the concept art.")}),
                **gpt_image_options(),
                "name": ("STRING", {"default": "part-views", "tooltip": (
                    "Names the run's folder, output/<name>_<number>, and its zip.")}),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    def isolate(self, concept, parts, directives, front_prompt, model, quality, size, name, dynprompt=None,
                unique_id=None):
        from comfy_execution.graph_utils import GraphBuilder
        require_gpt_image_node()
        settings = checked_settings(model, quality, size)
        part_list = parts_of(parts)
        concept_link = dynprompt.get_node(unique_id)["inputs"]["concept"]
        folder = next_run_folder(folder_paths.get_output_directory(), safe_name(name, "part-views"))
        builder = GraphBuilder()
        fronts = isolated_parts_graph(builder, concept_link, part_list, directives, front_prompt, settings)
        print(f"[IsolateParts] {len(part_list)} fronts for {folder}")
        return {"result": (fronts.out(0), [part.name for part in part_list], folder), "expand": builder.finalize()}


class IsolatePart:
    CATEGORY = "vexel"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("front", "part")
    OUTPUT_TOOLTIPS = ("The part's front, with its background in alpha.", "The part's name, safe for file names.")
    FUNCTION = "isolate"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "concept": ("IMAGE", {"tooltip": "The concept art the part is taken from."}),
                "part": ("STRING", {"default": "part", "tooltip": "The part's name, used for its file names."}),
                "description": ("STRING", {"multiline": True, "default": "", "tooltip": (
                    "Tells GPT Image which part of the concept art it is. Empty uses the name.")}),
                "directives": ("STRING", {"multiline": True, "default": DEFAULT_DIRECTIVES, "tooltip": (
                    "Rules added to the prompt. {part}, {description} and {view} are replaced.")}),
                "front_prompt": ("STRING", {"multiline": True, "default": DEFAULT_FRONT_PROMPT, "tooltip": (
                    "Draws the part's front from the concept art.")}),
                **gpt_image_options(),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    def isolate(self, concept, part, description, directives, front_prompt, model, quality, size, dynprompt=None,
                unique_id=None):
        from comfy_execution.graph_utils import GraphBuilder
        require_gpt_image_node()
        settings = checked_settings(model, quality, size)
        isolated = part_of(part, description)
        concept_link = dynprompt.get_node(unique_id)["inputs"]["concept"]
        builder = GraphBuilder()
        front = front_node(builder, concept_link, isolated, directives, front_prompt, settings)
        print(f"[IsolatePart] {isolated.name}: {isolated.description}")
        return {"result": (front.out(0), isolated.name), "expand": builder.finalize()}


class CollectPartFronts:
    CATEGORY = "vexel/internal"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "collect"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def collect(self, **images):
        return (numbered_images(images),)


class SavePartViews:
    CATEGORY = "vexel"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"forceInput": True, "tooltip": (
                    "Inside the output directory; the zip of its pictures is saved next to it.")}),
                "part": ("STRING", {"forceInput": True}),
                "front": ("IMAGE",),
            },
            "optional": {view: ("IMAGE",) for view in TRIPO_VIEWS if view != "front"},
        }

    @classmethod
    def IS_CHANGED(cls, **inputs):
        return float("nan")

    def save(self, folder, part, **views):
        run_folder = folder_inside(folder_paths.get_output_directory(), folder)
        part_name = safe_name(part, "part")
        for view in TRIPO_VIEWS:
            if views.get(view) is None:
                continue
            path = view_path(run_folder, part_name, view)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as file:
                file.write(png_of(views[view]))
        zip_path = f"{run_folder}.zip"
        write_zip(run_folder, zip_path)
        summary = f"{part_name} saved into {zip_path}"
        print(f"[SavePartViews] {summary}")
        return {"ui": {"text": [summary], "vox_files": [saved_file_of(zip_path)]}}


class PaintPartViews:
    CATEGORY = "vexel"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("views", "labels")
    OUTPUT_IS_LIST = (True, True)
    OUTPUT_TOOLTIPS = (
        "Each part's front, then each view it was painted from, one after another.",
        "Each picture's <part>-<view>, in the same order.",
    )
    INPUT_IS_LIST = True
    FUNCTION = "paint"

    @classmethod
    def INPUT_TYPES(cls):
        def view_toggle(view, default):
            return ("BOOLEAN", {"default": default, "tooltip": f"Paint each part {VIEW_DESCRIPTIONS[view]}."})
        return {
            "required": {
                "part": ("STRING", {"forceInput": True, "tooltip": "Each part's name, from Isolate Parts."}),
                "front": ("IMAGE", {"tooltip": "Each part's front, from Isolate Parts."}),
                "normal_maps": ("IMAGE", {"tooltip": (
                    "Hy3D Render MultiView's normal_maps, with Hy3D Camera Config's default six cameras: each view's "
                    "shape and camera.")}),
                "directives": ("STRING", {"multiline": True, "default": DEFAULT_DIRECTIVES, "tooltip": (
                    "Rules added to every view's prompt. {part} and {view} are replaced.")}),
                "view_prompt": ("STRING", {"multiline": True, "default": DEFAULT_GUIDED_VIEW_PROMPT, "tooltip": (
                    "Paints each view from the front and Hunyuan3D's surface-normal render of it.")}),
                "left": view_toggle("left", True),
                "back": view_toggle("back", True),
                "right": view_toggle("right", True),
                "top": view_toggle("top", True),
                "bottom": view_toggle("bottom", False),
                **gpt_image_options(),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    def paint(self, part, front, normal_maps, directives, view_prompt, left, back, right, top, bottom, model,
              quality, size, dynprompt=None, unique_id=None):
        from comfy_execution.graph_utils import GraphBuilder
        require_gpt_image_node()
        settings = checked_settings(model[0], quality[0], size[0])
        links = dynprompt[0].get_node(unique_id[0])["inputs"]
        views = part_views_of({"left": left[0], "back": back[0], "right": right[0], "top": top[0],
                               "bottom": bottom[0]})
        builder = GraphBuilder()
        collected, labels = guided_views_graph(builder, links["front"], links["normal_maps"], part, views,
                                               (directives[0], view_prompt[0]), settings)
        print(f"[PaintPartViews] {len(part)} parts, {len(views) - 1} views each")
        return {"result": (collected.out(0), labels), "expand": builder.finalize()}


class PickPartImage:
    CATEGORY = "vexel/internal"
    RETURN_TYPES = ("IMAGE",)
    INPUT_IS_LIST = True
    FUNCTION = "pick"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "index": ("INT", {"default": 0, "min": 0}),
                "view": ("INT", {"default": -1, "min": -1}),
                "turned": ("BOOLEAN", {"default": False}),
            },
        }

    def pick(self, images, index, view, turned):
        return (picked(images, index[0], view[0], turned[0]),)
