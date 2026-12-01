from .nodes import CollectPartFronts, FrameFrontAndSideViews, FrameFrontView, GeneratePartViews, IsolatePart, IsolateParts, LoadNumberedImage, LoadNumberedViews, PaintPartViews, PaintVoxelsFromViews, PickPartImage, SavePartView, SavePartViews, SaveVoxelsAsVox, SaveVoxelsToVoxCollection, VoxelizeTexturedMesh


NODE_CLASS_MAPPINGS = {
    "SaveVoxelsAsVox": SaveVoxelsAsVox,
    "SaveVoxelsToVoxCollection": SaveVoxelsToVoxCollection,
    "LoadNumberedImage": LoadNumberedImage,
    "LoadNumberedViews": LoadNumberedViews,
    "FrameFrontAndSideViews": FrameFrontAndSideViews,
    "FrameFrontView": FrameFrontView,
    "PaintVoxelsFromViews": PaintVoxelsFromViews,
    "VoxelizeTexturedMesh": VoxelizeTexturedMesh,
    "GeneratePartViews": GeneratePartViews,
    "SavePartView": SavePartView,
    "IsolateParts": IsolateParts,
    "IsolatePart": IsolatePart,
    "CollectPartFronts": CollectPartFronts,
    "SavePartViews": SavePartViews,
    "PaintPartViews": PaintPartViews,
    "PickPartImage": PickPartImage,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveVoxelsAsVox": "Save Voxels as .vox",
    "SaveVoxelsToVoxCollection": "Save Voxels to Multi-Model .vox",
    "LoadNumberedImage": "Load Numbered Image",
    "LoadNumberedViews": "Load Numbered Views",
    "FrameFrontAndSideViews": "Frame Front, Side and Back Views",
    "FrameFrontView": "Frame Front View",
    "PaintVoxelsFromViews": "Paint Hunyuan3D Voxels from Views",
    "VoxelizeTexturedMesh": "Voxelize Textured Hunyuan3D Mesh",
    "GeneratePartViews": "Generate Part Views with GPT Image",
    "SavePartView": "Save Part View to Zip",
    "IsolateParts": "Isolate Parts with GPT Image",
    "IsolatePart": "Isolate Part with GPT Image",
    "CollectPartFronts": "Collect Part Fronts",
    "SavePartViews": "Save Part Views to Zip",
    "PaintPartViews": "Paint Part Views with GPT Image",
    "PickPartImage": "Pick Part Image",
}
WEB_DIRECTORY = "./web"
