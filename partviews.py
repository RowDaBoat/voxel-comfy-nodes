import io
import os
import zipfile
from dataclasses import dataclass

import numpy
from PIL import Image

from .naming import safe_name


GPT_IMAGE_NODE = "OpenAIGPTImageNodeV2"
SAVE_NODE = "SavePartView"
COLLECT_NODE = "CollectPartFronts"
TRIPO_VIEWS = ("front", "left", "back", "right")
PICK_NODE = "PickPartImage"
HUNYUAN_CAMERAS = {"left": (1, False), "back": (2, False), "right": (3, False), "top": (4, False), "bottom": (5, True)}
GUIDES = ("normals", "painted", "normals and painted")
GUIDE_INPUTS = {"normals": "normal_maps", "painted": "painted_views"}
GUIDE_DESCRIPTIONS = {
    "normals": (
        "a surface-normal render of the {part}'s exact shape, {view}; its colors only show which way the surface "
        "faces, they are not the {part}'s colors"
    ),
    "painted": (
        "a rough painted render of the {part}'s exact shape, {view}; its colors and markings are unreliable"
    ),
}
DEFAULT_GUIDED_VIEW_PROMPT = (
    "Image 1 shows the {part} as a front elevation. {guides} Draw the {part} exactly as the render shows it: the "
    "same outline, size, position and camera, with nothing beyond its outline. Give it the materials, colors, wear "
    "and details of image 1, carried around to this side; where image 1 does not show this side, continue its "
    "materials plausibly."
)
MODELS = ("gpt-image-2.5-flare", "gpt-image-2.5-sunburst", "gpt-image-1.5")
LEGACY_MODEL = "gpt-image-1.5"
QUALITIES = ("low", "medium", "high", "xhigh", "max")
LEGACY_QUALITIES = ("low", "medium", "high")
SIZES = ("1024x1024", "1024x1536", "1536x1024", "2048x2048", "auto")
LEGACY_SIZES = ("auto", "1024x1024", "1024x1536", "1536x1024")
OPTIONAL_VIEWS = ("back", "left", "right", "top", "bottom")
VIEW_DESCRIPTIONS = {
    "front": (
        "as a front elevation: the camera looks straight at its front face, so its top, bottom and sides are not "
        "visible"
    ),
    "back": (
        "as a back elevation: turned around so the camera looks straight at its back face; its front face is not "
        "visible, and its left side is on the left of the picture"
    ),
    "left": (
        "as a left side elevation: turned so the camera looks straight at its left side; its front face is not "
        "visible, only its edge along the left of the picture"
    ),
    "right": (
        "as a right side elevation: turned so the camera looks straight at its right side; its front face is not "
        "visible, only its edge along the right of the picture"
    ),
    "top": (
        "as a top plan view: the camera looks straight down at its top face from directly above; its front face is "
        "not visible, only its top edge along the bottom of the picture, and its left side is on the right"
    ),
    "bottom": (
        "as a bottom plan view: the camera looks straight up at its underside from directly below; its front face is "
        "not visible, only its bottom edge along the top of the picture, and its left side is on the right"
    ),
}
DEFAULT_DIRECTIVES = (
    "Show only the {part}: no other objects, no floor, no cast shadow, and no added text, labels or captions; "
    "keep the markings the {part} itself has.\n"
    "Flat, even, shadowless lighting that shows the true colors of its materials, "
    "with no highlights, reflections or ambient occlusion.\n"
    "A flat technical-drawing view: orthographic, no perspective or vanishing points, the camera square to the "
    "{part}, the whole {part} centered in the picture with a small margin, the image must not be stretched to fill.\n"
    "Transparent background."
)
DEFAULT_FRONT_PROMPT = (
    "The image is concept art of a scene, drawn from an angled camera. Draw only the {part}, {description}, {view}. "
    "Ignore the camera angle and perspective of the concept art, and leave out anything attached to the {part} that "
    "is not part of it."
)
DEFAULT_VIEW_PROMPT = (
    "The image shows the {part} as a front elevation. Draw the same {part}, identical in shape, proportions, colors "
    "and details, {view}. Do not repeat the front view."
)


@dataclass
class Part:
    name: str
    description: str


@dataclass
class ImageSettings:
    model: str
    quality: str
    size: str


def parts_of(text):
    parts = []
    for line in text.splitlines():
        if not line.strip():
            continue
        label, _, description = line.partition(":")
        name = safe_name(label.strip(), "")
        if not name:
            raise ValueError(f"the part {line.strip()!r} has no name before its ':'")
        if any(part.name == name for part in parts):
            raise ValueError(f"two parts are named {name!r}")
        parts.append(Part(name, description.strip() or label.strip()))
    if not parts:
        raise ValueError("list at least one part, one per line")
    return parts


def views_of(selected):
    return ["front"] + [view for view in OPTIONAL_VIEWS if selected.get(view)]


def checked_settings(model, quality, size):
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}, pick one of {', '.join(MODELS)}")
    if model == LEGACY_MODEL and quality not in LEGACY_QUALITIES:
        raise ValueError(f"{model} only has the qualities {', '.join(LEGACY_QUALITIES)}")
    if model == LEGACY_MODEL and size not in LEGACY_SIZES:
        raise ValueError(f"{model} only has the sizes {', '.join(LEGACY_SIZES)}")
    return ImageSettings(model, quality, size)


def prompt_for(template, directives, part, view):
    text = f"{template.strip()}\n\n{directives.strip()}".strip()
    for placeholder, value in (("{part}", part.name.replace("_", " ")), ("{description}", part.description),
                               ("{view}", VIEW_DESCRIPTIONS[view])):
        text = text.replace(placeholder, value)
    return text


def gpt_image_inputs(prompt, images, settings):
    inputs = {
        "prompt": prompt,
        "model": settings.model,
        "model.size": settings.size,
        "model.background": "transparent",
        "model.quality": settings.quality,
        "n": 1,
        "seed": 0,
    }
    if settings.model != LEGACY_MODEL:
        inputs["model.custom_width"] = 1024
        inputs["model.custom_height"] = 1024
    for number, image in enumerate(images, 1):
        inputs[f"model.images.image_{number}"] = image
    return inputs


def front_node(builder, concept, part, directives, front_prompt, settings):
    return builder.node(GPT_IMAGE_NODE, **gpt_image_inputs(
        prompt_for(front_prompt, directives, part, "front"), [concept], settings))


def isolated_parts_graph(builder, concept, parts, directives, front_prompt, settings):
    fronts = [front_node(builder, concept, part, directives, front_prompt, settings) for part in parts]
    return builder.node(COLLECT_NODE, **{f"image_{number}": front.out(0) for number, front in enumerate(fronts, 1)})


def guide_kinds(guide):
    if guide not in GUIDES:
        raise ValueError(f"unknown guide {guide!r}, pick one of {', '.join(GUIDES)}")
    return [kind for kind in ("normals", "painted") if kind in guide]


def guides_sentence(kinds):
    return " ".join(f"Image {number} is {GUIDE_DESCRIPTIONS[kind]}." for number, kind in enumerate(kinds, 2))


def guided_view_prompt(template, directives, part_name, view, kinds):
    text = f"{template.strip()}\n\n{directives.strip()}".strip().replace("{guides}", guides_sentence(kinds))
    for placeholder, value in (("{part}", part_name.replace("_", " ")), ("{description}", part_name.replace("_", " ")),
                               ("{view}", VIEW_DESCRIPTIONS[view])):
        text = text.replace(placeholder, value)
    return text


def picked_image(builder, images, index, view=-1, turned=False):
    return builder.node(PICK_NODE, images=images, index=index, view=view, turned=turned).out(0)


def guided_views_graph(builder, fronts, guides, part_names, views, prompts, settings):
    directives, view_prompt = prompts
    kinds = list(guides)
    images = []
    labels = []
    for index, part_name in enumerate(part_names):
        front = picked_image(builder, fronts, index)
        images.append(front)
        labels.append(f"{part_name}-front")
        for view in views:
            if view == "front":
                continue
            camera, turned = HUNYUAN_CAMERAS[view]
            references = [front] + [picked_image(builder, guides[kind], index, camera, turned) for kind in kinds]
            painted = builder.node(GPT_IMAGE_NODE, **gpt_image_inputs(
                guided_view_prompt(view_prompt, directives, part_name, view, kinds), references, settings))
            images.append(painted.out(0))
            labels.append(f"{part_name}-{view}")
    collected = builder.node(COLLECT_NODE, **{f"image_{number}": image for number, image in enumerate(images, 1)})
    return collected, labels


def picked(images, index, view, turned):
    image = images[index]
    if view >= 0:
        image = image[view:view + 1]
    if turned:
        image = image.flip(1).flip(2)
    return image


def numbered_images(images):
    return [images[key] for key in sorted(images, key=lambda key: int(key.rpartition("_")[2]))]


def part_views_graph(builder, concept, parts, views, prompts, settings, folder):
    directives, front_prompt, view_prompt = prompts
    previous = None
    for part in parts:
        front = front_node(builder, concept, part, directives, front_prompt, settings)
        for view in views:
            if view == "front":
                image = front
            else:
                image = builder.node(GPT_IMAGE_NODE, **gpt_image_inputs(
                    prompt_for(view_prompt, directives, part, view), [front.out(0)], settings))
            save_inputs = {"image": image.out(0), "folder": folder, "part": part.name, "view": view}
            if previous is not None:
                save_inputs["previous"] = previous
            previous = builder.node(SAVE_NODE, **save_inputs).out(0)
    return previous


def next_run_folder(output_directory, name):
    number = 1
    while (os.path.exists(os.path.join(output_directory, f"{name}_{number:05}"))
           or os.path.exists(os.path.join(output_directory, f"{name}_{number:05}.zip"))):
        number += 1
    return f"{name}_{number:05}"


def png_of(image):
    pixels = (image[0].clamp(0, 1).cpu().numpy() * 255).round().astype(numpy.uint8)
    channels = 4 if pixels.shape[-1] >= 4 else 3
    buffer = io.BytesIO()
    Image.fromarray(pixels[..., :channels], "RGBA" if channels == 4 else "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def view_path(folder, part, view):
    return os.path.join(folder, part, f"{part}-{view}.png")


def saved_pngs(folder):
    found = []
    for root, _, files in os.walk(folder):
        found.extend(os.path.join(root, name) for name in files if name.endswith(".png"))
    return sorted(found)


def write_zip(folder, zip_path):
    temporary = f"{zip_path}.partial"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in saved_pngs(folder):
            archive.write(path, os.path.relpath(path, folder).replace(os.sep, "/"))
    os.replace(temporary, zip_path)
