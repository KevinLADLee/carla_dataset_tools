import argparse
import struct

import numpy as np
import open3d as o3d


def convert_kitti_bin_to_pcd(filepath: str):
    """Read XYZ from KITTI float32 XYZI records, rejecting a truncated final record."""
    record = struct.Struct("ffff")
    with open(filepath, "rb") as stream:
        points = [
            record.unpack(data)[:3]
            for data in iter(lambda: stream.read(record.size), b"")
        ]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points))
    return cloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", type=str, help="File to visualize")
    o3d.visualization.draw_geometries([convert_kitti_bin_to_pcd(parser.parse_args().s)])


if __name__ == "__main__":
    main()
