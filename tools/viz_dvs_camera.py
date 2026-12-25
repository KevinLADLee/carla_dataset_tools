#!/usr/bin/env python3
"""
DVS相机可视化工具
参考manual_control.py的可视化逻辑 + viz_lidar.py的设计模式
支持NPY格式DVS事件数据可视化
"""

import numpy as np
from pathlib import Path
import argparse
import json
import logging

logger = logging.getLogger(__name__)


class DVSVisualizer:
    def __init__(self, data_source: str, display_size: tuple = (1920, 1080)):
        self.data_source = Path(data_source)
        self.display_size = display_size
        self.positive_color = [0, 0, 255]  # 蓝色（正事件）
        self.negative_color = [255, 0, 0]  # 红色（负事件）
        self.metadata = self._load_metadata()

    def _load_metadata(self):
        """加载传感器元数据"""
        folder = self.data_source.parent if self.data_source.is_file() else self.data_source
        metadata_file = folder / 'sensor_metadata.json'
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                logger.info(f"Loaded metadata: image_size={metadata.get('image_size', 'unknown')}")
                return metadata
            except Exception as e:
                logger.warning(f"Failed to load metadata: {e}")
        return {}

    def get_image_size(self):
        """获取图像尺寸（从元数据或使用默认值）"""
        if self.metadata and 'image_size' in self.metadata:
            width, height = self.metadata['image_size']
            return (height, width)  # 返回 (height, width) 格式
        return self.display_size[::-1]

    def load_npy_file(self, npy_path: Path) -> np.ndarray:
        """加载NPY事件数据"""
        events = np.load(npy_path, allow_pickle=False)
        if events.dtype.fields:
            if events.ndim != 1 or not {'x', 'y', 't', 'pol'}.issubset(events.dtype.fields):
                raise ValueError(f'Invalid DVS event fields in {npy_path}')
            polarity = events['pol']
        else:
            if events.ndim != 2 or events.shape[1] != 4:
                raise ValueError(f'Expected DVS events with four columns in {npy_path}')
            polarity = events[:, 3]
        if np.any((polarity != 0) & (polarity != 1)):
            raise ValueError(f'Invalid DVS polarity in {npy_path}')
        logger.debug(f"Loaded {len(events)} events from {npy_path.name}")
        return events

    def render_events(self, events: np.ndarray, image_size: tuple = None) -> np.ndarray:
        """
        渲染DVS事件为图像
        基于manual_control.py：蓝色正事件，红色负事件
        """
        if image_size is None:
            image_size = self.get_image_size()

        height, width = image_size
        vis_img = np.zeros((height, width, 3), dtype=np.uint8)

        if len(events) == 0:
            return vis_img

        # CARLA DVS格式：结构化数组 [x, y, t, pol]
        try:
            # 如果是结构化数组
            if events.dtype.fields:
                x_coords = events['x']
                y_coords = events['y']
                polarities = events['pol']
            else:
                # 如果是普通数组
                x_coords = events[:, 0]
                y_coords = events[:, 1]
                polarities = events[:, 3]

            # 过滤有效坐标
            valid_mask = (x_coords < width) & (y_coords < height)
            x_coords = x_coords[valid_mask]
            y_coords = y_coords[valid_mask]
            polarities = polarities[valid_mask]

            # 渲染事件
            for x, y, pol in zip(x_coords, y_coords, polarities):
                color = self.positive_color if pol else self.negative_color
                vis_img[int(y), int(x)] = color

        except (IndexError, KeyError) as e:
            logger.error(f"Failed to render events: {e}")

        return vis_img

    def visualize_single_file(self, npy_path: Path):
        """可视化单个NPY文件"""
        import matplotlib.pyplot as plt
        logger.info(f"Visualizing single file: {npy_path}")

        events = self.load_npy_file(npy_path)
        image_size = self.get_image_size()
        vis_img = self.render_events(events, image_size)

        # 统计信息
        if len(events) > 0:
            try:
                if events.dtype.fields:
                    positive_count = np.sum(events['pol'] == True)
                    negative_count = np.sum(events['pol'] == False)
                else:
                    positive_count = np.sum(events[:, 3] == 1)
                    negative_count = np.sum(events[:, 3] == 0)
            except (IndexError, KeyError):
                positive_count = negative_count = 0
        else:
            positive_count = negative_count = 0

        plt.figure(figsize=(12, 8))
        plt.imshow(vis_img)
        plt.title(f'DVS Events - {npy_path.name}\\n'
                 f'Positive: {positive_count}, Negative: {negative_count}, Total: {len(events)}')
        plt.axis('off')

        # 添加文本信息
        info_text = f'Image Size: {image_size[1]}x{image_size[0]}\\n'
        if self.metadata:
            info_text += f"Sensor: {self.metadata.get('sensor_type', 'unknown')}\\n"
            info_text += f"Data Format: {self.metadata.get('data_format', 'unknown')}"

        plt.figtext(0.02, 0.02, info_text, fontsize=10,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.3))

        plt.tight_layout()
        plt.show()

    def visualize_directory(self, fps: int = 30):
        """目录动画播放"""
        import matplotlib.pyplot as plt
        import matplotlib.animation as animation
        npy_files = sorted(self.data_source.glob("*.npy"))
        if not npy_files:
            raise ValueError(f"No NPY files found in {self.data_source}")

        logger.info(f"Found {len(npy_files)} NPY files for animation")

        image_size = self.get_image_size()

        # 加载第一帧初始化显示
        first_events = self.load_npy_file(npy_files[0])
        vis_img = self.render_events(first_events, image_size)

        fig, ax = plt.subplots(figsize=(12, 8))
        img_plot = ax.imshow(vis_img)
        ax.axis('off')

        # 动画更新函数
        def update_frame(frame_idx):
            if frame_idx < len(npy_files):
                events = self.load_npy_file(npy_files[frame_idx])
                vis_img = self.render_events(events, image_size)
                img_plot.set_array(vis_img)

                # 统计当前帧信息
                if len(events) > 0:
                    try:
                        if events.dtype.fields:
                            positive_count = np.sum(events['pol'] == True)
                            negative_count = np.sum(events['pol'] == False)
                        else:
                            positive_count = np.sum(events[:, 3] == 1)
                            negative_count = np.sum(events[:, 3] == 0)
                    except (IndexError, KeyError):
                        positive_count = negative_count = 0
                else:
                    positive_count = negative_count = 0

                ax.set_title(f'DVS Events - Frame {frame_idx+1}/{len(npy_files)} - {npy_files[frame_idx].name}\\n'
                           f'Positive: {positive_count}, Negative: {negative_count}')

            return [img_plot]

        # 创建动画
        ani = animation.FuncAnimation(
            fig, update_frame, frames=len(npy_files),
            interval=1000//fps, blit=True, repeat=True
        )

        plt.tight_layout()
        plt.show()

        return ani

    def print_statistics(self):
        """打印数据统计信息"""
        npy_files = ([self.data_source] if self.data_source.is_file()
                     else sorted(self.data_source.glob("*.npy")))
        if not npy_files:
            raise ValueError(f"No NPY files found in {self.data_source}")

        total_events = 0
        positive_events = 0
        negative_events = 0

        print(f"Analyzing {len(npy_files)} NPY files...")

        for npy_file in npy_files:
            try:
                events = self.load_npy_file(npy_file)
                total_events += len(events)
                polarities = events['pol'] if events.dtype.fields else events[:, 3]
                positive_events += np.count_nonzero(polarities == 1)
                negative_events += np.count_nonzero(polarities == 0)
            except (OSError, EOFError, ValueError, TypeError, IndexError) as e:
                raise ValueError(f"Failed to analyze {npy_file}: {e}") from e

        print(f"\\n=== DVS Data Statistics ===")
        print(f"Total files: {len(npy_files)}")
        print(f"Total events: {total_events:,}")
        print(f"Positive events: {positive_events:,}")
        print(f"Negative events: {negative_events:,}")
        print(f"Average events per frame: {total_events/len(npy_files):.1f}")

        if self.metadata:
            print(f"\\n=== Sensor Info ===")
            print(f"Sensor type: {self.metadata.get('sensor_type', 'unknown')}")
            print(f"Image size: {self.metadata.get('image_size', 'unknown')}")
            print(f"Data format: {self.metadata.get('data_format', 'unknown')}")


def main():
    parser = argparse.ArgumentParser(description='DVS相机可视化工具')
    parser.add_argument('source', help='NPY文件或目录路径')
    parser.add_argument('--fps', type=int, default=30, help='动画播放帧率 (默认: 30)')
    parser.add_argument('--size', nargs=2, type=int, default=[1920, 1080],
                       metavar=('WIDTH', 'HEIGHT'),
                       help='图像尺寸 width height (默认: 1920 1080)')
    parser.add_argument('--stats', action='store_true',
                       help='显示数据统计信息')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='日志级别 (默认: INFO)')

    args = parser.parse_args()

    # 设置日志级别
    logging.basicConfig(level=getattr(logging, args.log_level))

    # 创建可视化器
    visualizer = DVSVisualizer(args.source, tuple(args.size))

    source_path = Path(args.source)
    if not (source_path.is_dir() or (source_path.is_file() and source_path.suffix == '.npy')):
        parser.error(f"路径不存在或不是 NPY 文件: {args.source}")
    try:
        if args.stats:
            visualizer.print_statistics()
        elif source_path.is_file():
            visualizer.visualize_single_file(source_path)
        elif args.fps > 0:
            visualizer.visualize_directory(args.fps)
        else:
            parser.error('--fps 必须大于零')
    except ImportError:
        parser.error("图形显示需要 matplotlib。可运行 pip install matplotlib 或使用 --stats。")
    except (OSError, EOFError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
