import numpy as np
import os
from osgeo import gdal
from glob import glob


def read_image(file_path: str) -> np.ndarray:
    ds = gdal.Open(file_path)
    if ds is None:
        raise RuntimeError(f"Failed to open {file_path}")
    
    bands = ds.RasterCount
    if bands == 1:
        img = ds.GetRasterBand(1).ReadAsArray()
    else:
        img = np.stack([ds.GetRasterBand(i + 1).ReadAsArray() for i in range(bands)], axis=0)
        img = np.transpose(img, (1, 2, 0))

    ds = None
    return img


def read_image_uint8(file_path: str) -> np.ndarray:
    ds = gdal.Open(file_path)
    if ds is None:
        raise RuntimeError(f"Failed to open {file_path}")
    
    bands = ds.RasterCount
    if bands == 1:
        img = ds.GetRasterBand(1).ReadAsArray()
    else:
        img = np.stack([ds.GetRasterBand(i + 1).ReadAsArray() for i in range(bands)], axis=0)
        img = np.transpose(img, (1, 2, 0))

    ds = None

    img = img.astype(np.float32)
    min_val = np.min(img)
    max_val = np.max(img)

    if max_val > min_val:
        img = (img - min_val) / (max_val - min_val) * 255
    else:
        img = np.zeros_like(img)

    return img.astype(np.uint8)


def get_geotransform(file_path) -> tuple:
    ds = gdal.Open(file_path)
    if ds is None:
        raise RuntimeError(f"Failed to open {file_path}")
    geo = ds.GetGeoTransform()
    proj = ds.GetProjection()
    ds = None
    if geo == (0, 1.0, 0, 0, 0, 1.0):
        return None, None
    else:
        return geo, proj
    
    
SUPPORTED_EXT = [".tif", ".tiff", ".img", ".nc"]


def is_raster_file(path: str) -> bool:
    return any(path.lower().endswith(ext) for ext in SUPPORTED_EXT)


def find_raster_files(folder: str):
    """Return all raster files in folder."""
    rasters = []

    for f in os.listdir(folder):
        path = os.path.join(folder, f)

        if os.path.isfile(path) and is_raster_file(path):
            rasters.append(path)

    return rasters


def choose_raster_by_keyword(files, keyword):
    """Try selecting raster by keyword like NDVI/LST."""
    keyword = keyword.lower()

    for f in files:
        if keyword in os.path.basename(f).lower():
            return f

    return None


def resolve_raster_path(path: str | None = None):

    # 1 如果 path 存在直接用
    if path and os.path.exists(path):
        return path

    # 2 搜索 benchmark
    rasters = glob("benchmark/data/**/*.tif", recursive=True)

    if len(rasters) == 0:
        raise RuntimeError("No raster found in benchmark/data")

    # 3 根据关键词匹配
    if path:
        for r in rasters:
            if path.lower() in os.path.basename(r).lower():
                return r

    # 4 自动 NDVI
    for r in rasters:
        if "ndvi" in r.lower():
            return r

    # 5 自动 LST
    for r in rasters:
        if "lst" in r.lower():
            return r

    return rasters[0]

def open_raster(path: str | None = None):

    resolved = resolve_raster_path(path)

    ds = gdal.Open(resolved)

    if ds is None:
        raise RuntimeError(f"Failed to open raster: {resolved}")

    return ds