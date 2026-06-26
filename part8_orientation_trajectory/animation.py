# ロボットのアニメーションを実施

# ライブラリの読み込み
# 型ヒントを文字列として扱い、未importのクラス名を型ヒントに書いてもエラーにしない設定
from __future__ import annotations

import numpy as np                      # 数値計算
import matplotlib.pyplot as plt         # 描画用
import matplotlib.animation as ani      # アニメーション用
import matplotlib.patches as patches    # 2次元形状の描画
from mpl_toolkits.mplot3d.art3d import Poly3DCollection     # 3次元形状の描画

# 自作モジュールの読み込み
from constant import *      # 定数
from rotation import Rotation   # 回転行列


class RRTRobotAnimation:
    """
    ロボットの動きのアニメーション

    プロパティ
        _figure: 描画枠
        _axis: 描画内容

    publicメソッド (全てのクラスから参照可能)
        plot_animation(): アニメーション作成

    protectedメソッド (自クラスまたは子クラスが参照可能)
        _reset2D(): 2次元データのリセット
    """
    # 定数の定義
    _ANIMATION_NAME = "robot_animation.gif"
    _PLOT_NAME      = "robot_plot.gif"
    _STRICT_POS     = 0.2

    def __init__(self) -> None:
        """
        コンストラクタ
        """
        self._rot = Rotation()

    def _reset2D(self) -> None:
        """
        2次元データのリセット
        """
        self._figure = plt.Figure()
        self._axis = self._figure.add_subplot(111)

        self._axis.set_xlabel("X")
        self._axis.set_ylabel("Y")

        self._axis.grid()
        self._axis.set_aspect("equal")

    def _plot_circle(self, x: float, y: float, radius: float) -> None:
        """
        円の描画
        """
        circle = patches.Circle((x, y), radius, color="gray", alpha=0.5)
        self._axis.add_patch(circle)

    def _plot_rectangle(self, center: np.ndarray, width: float, height: float, angle: float) -> None:
        """
        長方形の描画
        """
        xy = np.array([center[0] - width / 2, center[1] - height / 2])
        rect = patches.Rectangle(xy, width, height, angle=angle, color="gray", alpha=0.5)
        self._axis.add_patch(rect)

    def _plot_ball(self, center: np.ndarray, radius: float) -> None:
        """
        球の描画
        """
        self._axis.plot_wireframe(self._x * radius + center[0], self._y * radius + center[1], self._z * radius + center[2], color="gray", alpha=0.5)

    def _plot_cuboid(self, center: np.ndarray, x: float, y: float, z: float, rotation: np.ndarray) -> None:
        """
        直方体の描画
        """
        points = np.array([[center[0] - x / 2, center[1] - y / 2, center[2] - z / 2],
                           [center[0] + x / 2, center[1] - y / 2, center[2] - z / 2],
                           [center[0] + x / 2, center[1] + y / 2, center[2] - z / 2],
                           [center[0] - x / 2, center[1] + y / 2, center[2] - z / 2],
                           [center[0] - x / 2, center[1] - y / 2, center[2] + z / 2],
                           [center[0] + x / 2, center[1] - y / 2, center[2] + z / 2],
                           [center[0] + x / 2, center[1] + y / 2, center[2] + z / 2],
                           [center[0] - x / 2, center[1] + y / 2, center[2] + z / 2]])

        verts = [[points[0], points[1], points[2], points[3]],
                 [points[4], points[5], points[6], points[7]],
                 [points[0], points[1], points[5], points[4]],
                 [points[2], points[3], points[7], points[6]],
                 [points[1], points[2], points[6], points[5]],
                 [points[4], points[7], points[3], points[0]]]

        self._axis.add_collection3d(Poly3DCollection(verts))

    def _plot_environment(self, environment: Robot3DEnv) -> None:
        """
        干渉物の描画

        パラメータ
            environment: 経路生成時の環境 (Noneの場合は何もしない)
        """
        if environment is None:
            return

        for name, datas in environment.interferences.items():
            if name == INTERFERENCE.CIRCLE:
                for x, y, radius in datas:
                    self._plot_circle(x, y, radius)
            elif name == INTERFERENCE.RECTANGLE:
                for x, y, center_x, center_y, angle in datas:
                    self._plot_rectangle(np.array([center_x, center_y]), x, y, angle)
            elif name == INTERFERENCE.BALL:
                for x, y, z, radius in datas:
                    self._plot_ball(np.array([x, y, z]), radius)
            elif name == INTERFERENCE.CUBOID:
                for x, y, z, center_x, center_y, center_z, angle_x, angle_y, angle_z in datas:
                    rotation_x = self._rot.rot(np.deg2rad(angle_x), ROTATION_X_AXIS)
                    rotation_y = self._rot.rot(np.deg2rad(angle_y), ROTATION_Y_AXIS)
                    rotation_z = self._rot.rot(np.deg2rad(angle_z), ROTATION_Z_AXIS)
                    rotation = np.dot(rotation_z, np.dot(rotation_y, rotation_x))
                    self._plot_cuboid(np.array([center_x, center_y, center_z]), x, y, z, rotation)
            else:
                pass

    def _plot_2DAnimation(self, robot: Robot, all_link_thetas: np.ndarray, environment: Robot3DEnv, anime_file_name: str = "") -> None:
        """
        2次元アニメーションの作成
        """
        self._reset2D()

        imgs = []

        self._plot_environment(environment)

        position_trajectory = np.zeros((all_link_thetas.shape[0], DIMENSION_2D))

        start_pos   = robot.forward_kinematics(all_link_thetas[0])
        start_image = self._axis.scatter(start_pos[0], start_pos[1], color="cyan")
        end_pos   = robot.forward_kinematics(all_link_thetas[-1])
        end_image = self._axis.scatter(end_pos[0], end_pos[1], color="red")

        for i, thetas in enumerate(all_link_thetas):
            path_images = []
            all_link_pos = robot.forward_kinematics_all_link_pos(thetas)
            image = self._axis.plot(all_link_pos[:, 0], all_link_pos[:, 1], color="blue")
            path_images.extend(image)
            image = self._axis.scatter(all_link_pos[:, 0], all_link_pos[:, 1], color="black", alpha=0.5)
            path_images.extend([image])

            position_trajectory[i] = all_link_pos[-1]
            image = self._axis.plot(position_trajectory[:i + 1, 0], position_trajectory[:i + 1, 1], color="lime")
            path_images.extend(image)

            path_images.extend([start_image])
            path_images.extend([end_image])

            imgs.append(path_images)

        animation = ani.ArtistAnimation(self._figure, imgs)
        if anime_file_name:
            animation.save(anime_file_name, writer="imagemagick")
        else:
            animation.save(self._ANIMATION_NAME, writer="imagemagick")
        plt.show()

    def _reset3D(self) -> None:
        """
        3次元データのリセット
        """
        self._figure = plt.figure()
        self._axis = self._figure.add_subplot(111, projection="3d")

        theta_1_0 = np.linspace(0, np.pi * 2, 10)
        theta_2_0 = np.linspace(0, np.pi * 2, 10)
        theta_1, theta_2 = np.meshgrid(theta_1_0, theta_2_0)

        self._x = np.cos(theta_2) * np.sin(theta_1)
        self._y = np.sin(theta_2) * np.sin(theta_1)
        self._z = np.cos(theta_1)

    def _set_3DAxis(self, robot: Robot) -> None:
        """
        3次元データのラベルや範囲を設定
        """
        self._axis.set_xlabel("X")
        self._axis.set_ylabel("Y")
        self._axis.set_zlabel("Z")

        self._axis.grid()
        self._axis.set_aspect("equal")

    def _update_3Ddata(self, i: int, robot: Robot, all_link_thetas: np.ndarray, all_link_poses: np.ndarray, environment: Robot3DEnv) -> None:
        """
        3D(3次元)各データの更新

        パラメータ
            i: フレーム番号
            robot: ロボットクラス
            all_link_thetas: 始点から終点までの全角度
            all_link_poses: 始点から終点までの全位置
            environment: 経路生成時の環境 (Noneの場合は何もしない)
        """
        self._axis.clear()
        self._set_3DAxis(robot)

        self._plot_environment(environment)

        start_pos = robot.forward_kinematics(all_link_thetas[0])
        self._axis.scatter(start_pos[0], start_pos[1], start_pos[2], color="cyan")
        end_pos   = robot.forward_kinematics(all_link_thetas[-1])
        self._axis.scatter(end_pos[0], end_pos[1], end_pos[2], color="red")

        all_link_pos = robot.forward_kinematics_all_link_pos(all_link_thetas[i])
        self._axis.plot(all_link_pos[:, 0], all_link_pos[:, 1], all_link_pos[:, 2], color="blue")
        self._axis.scatter(all_link_pos[:, 0], all_link_pos[:, 1], all_link_pos[:, 2], color="black", alpha=0.5)
        self._axis.plot(all_link_poses[:i + 1, 0], all_link_poses[:i + 1, 1], all_link_poses[:i + 1, 2], color="lime")

        # 手先の姿勢を座標軸（x:赤 / y:緑 / z:青の矢印）で描く（向きの変化を見えるようにする）
        self._plot_orientation_axes(robot, all_link_thetas[i])

    def _plot_orientation_axes(self, robot: Robot, thetas: np.ndarray) -> None:
        """
        手先の姿勢を3本の矢印（手先に固定した座標軸）で描画する

        パラメータ
            robot: ロボットクラス
            thetas: ロボットの関節角度 [rad]
        """
        pose = robot.forward_kinematics(thetas)
        position = pose[:DIMENSION_3D]
        # Z-Y-Xオイラー角から回転行列を復元し，各列を手先のx/y/z軸ベクトルとして取り出す
        rotation = self._rot.rot_from_zyx_euler(pose[DIMENSION_3D:])

        # 矢印の長さ（短い手首リンクに合わせて見やすい長さにする）
        length = 0.5
        colors = ["red", "green", "blue"]
        for axis_idx in range(DIMENSION_3D):
            direction = rotation[:, axis_idx]
            self._axis.quiver(position[0], position[1], position[2],
                              direction[0], direction[1], direction[2],
                              length=length, color=colors[axis_idx], normalize=True)

    def _plot_3DAnimation(self, robot: Robot, all_link_thetas: np.ndarray, environment: Robot3DEnv, anime_file_name: str) -> None:
        """
        3次元アニメーションの作成

        パラメータ
            robot: ロボットクラス
            all_link_thetas: 全リンクの回転角度
            environment: 経路生成時の環境 (Noneの場合は何もしない)
            anime_file_name: アニメーションのファイル名
        """
        self._reset3D()

        all_link_poses = np.zeros((all_link_thetas.shape[0], DIMENSION_3D))
        for i, thetas in enumerate(all_link_thetas):
            poses = robot.forward_kinematics(thetas)
            all_link_poses[i] = poses[:DIMENSION_3D]

        n_frame = all_link_thetas.shape[0]
        animation = ani.FuncAnimation(self._figure, self._update_3Ddata, fargs=(robot, all_link_thetas, all_link_poses, environment), interval=100, frames=n_frame)

        if anime_file_name:
            animation.save(anime_file_name, writer="imagemagick")
        else:
            animation.save(self._ANIMATION_NAME, writer="imagemagick")
        plt.show()

    def plot_animation(self, dimension: int, robot: Robot, all_link_thetas: np.ndarray, environment: Robot3DEnv, anime_file_name: str = "") -> None:
        """
        アニメーション作成

        パラメータ
            dimension: 次元数
            robot: ロボットクラス
            all_link_thetas: 全リンクの回転角度
            environment: 経路生成時の環境 (Noneの場合は何もしない)
            anime_file_name: アニメーションのファイル名
        """
        if all_link_thetas.size == 0:
            raise ValueError(f"all_link_thetas's size is abnormal. all_link_thetas's size is {all_link_thetas.size}")

        if dimension == DIMENSION_2D:
            self._plot_2DAnimation(robot, all_link_thetas, environment, anime_file_name)
        elif dimension == DIMENSION_3D:
            self._plot_3DAnimation(robot, all_link_thetas, environment, anime_file_name)
        elif dimension == DIMENSION_6D:
            # 6軸ロボットアームの3次元アニメーション
            self._plot_3DAnimation(robot, all_link_thetas, environment, anime_file_name)
        else:
            raise ValueError(f"dimension is abnormal. dimension is {dimension}")
