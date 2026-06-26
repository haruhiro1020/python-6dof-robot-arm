# メイン処理

# ライブラリの読み込み
# 型ヒントを文字列として扱い、未importのクラス名を型ヒントに書いてもエラーにしない設定
from __future__ import annotations

import numpy as np                  # 数値計算
import matplotlib.pyplot as plt     # 描画

# 自作モジュールの読み込み
from constant import *              # 定数
from robot import Robot6DoF         # ロボットクラス


FORWARD_KINE = False               # True / False = 順運動学 / 逆運動学
LINE_WIDTH = 3                     # プロット時の線の太さ
GRAPH_FORWARD_FILE_NAME = "plot_6dof_forward_kinematics.png"
GRAPH_INVERSE_FILE_NAME = "plot_6dof_inverse_kinematics.png"


def forward(robot: Robot6DoF, thetas: np.ndarray, axis: figure.add_subplot, plot_flg: bool = True, label: bool = True) -> np.ndarray:
    """
    順運動学

    パラメータ
        robot: ロボットクラス
        thetas: 関節角度 [rad]
        axis: 3次元の描画軸
        plot_flg: 描画の有無 (True / False = 描画する / しない)
        label: 描画時のラベルの有無

    戻り値
        pose: 手先位置・姿勢
    """
    pose = robot.forward_kinematics(thetas)

    if plot_flg:
        plot(robot, thetas, axis, label=label)

    return pose


def inverse(robot: Robot6DoF, pose: np.ndarray, axis: figure.add_subplot, plot_flg: bool = True, right: bool = True, front: bool = True, above: bool = True, label: bool = True) -> np.ndarray:
    """
    逆運動学

    パラメータ
        robot: ロボットクラス
        pose: 手先位置・姿勢 [m] / [rad]
        axis: 3次元の描画軸
        plot_flg: 描画の有無 (True / False = 描画する / しない)
        right: 肘が右向きかどうか
        front: 正面かどうか
        above: 手首が上かどうか
        label: 描画時のラベルの有無

    戻り値
        thetas: 関節角度
    """
    thetas = robot.inverse_kinematics(pose, right=right, front=front, above=above)
    if plot_flg:
        plot(robot, thetas, axis)

    return thetas


def main() -> None:
    """
    メイン処理
    """
    # 6軸ロボットのリンク長
    links = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    # 6軸ロボットのインスタンスを作成
    robot = Robot6DoF(links)
    # プロット有無
    plot_flg = True
    # ラベル有無
    label = False

    # 逆運動学には複数の解（肘の向き・手首の向き）があるため，組み合わせを試す
    aboves = [True, False]
    rights = [True, False]

    # 順運動学で使用する関節角度 [deg] を定義
    deg_thetas = [60, ]
    candidate = np.deg2rad(deg_thetas)
    all_thetas = np.array([[theta1, theta2, theta3, theta4, theta5, theta6]
                           for theta1 in candidate for theta2 in candidate for theta3 in candidate
                           for theta4 in candidate for theta5 in candidate for theta6 in candidate])

    # 3次元グラフの作成
    fig = plt.figure()
    axis = fig.add_subplot(111, projection="3d")

    if FORWARD_KINE:
        # 順運動学
        file_name = GRAPH_FORWARD_FILE_NAME
        for thetas in all_thetas:
            pose = forward(robot, thetas, axis, plot_flg=plot_flg, label=label)
    else:
        # 逆運動学
        file_name = GRAPH_INVERSE_FILE_NAME
        for thetas in all_thetas:
            for above in aboves:
                for right in rights:
                    print(f"above = {above}")
                    print(f"right = {right}")
                    # 順運動学で手先の位置・姿勢を取得
                    pose1 = forward(robot, thetas, axis, plot_flg=False)
                    # 取得した位置・姿勢から逆運動学で関節角度を計算
                    theta = inverse(robot, pose1, axis, plot_flg=plot_flg, right=right, above=above)
                    print(f"theta = {theta}")
                    # 逆運動学の結果が正しいかを順運動学で再計算して確認
                    pose2 = forward(robot, theta, axis, plot_flg=False)
            print()

    if plot_flg:
        show(axis, file_name)


def show(axis: figure.add_subplot, graph_file_name: str) -> None:
    """
    描画する

    パラメータ
        axis: 3次元の描画軸
        graph_file_name: 描画ファイル名
    """
    axis.set_xlabel("X [m]")
    axis.set_ylabel("Y [m]")
    axis.set_zlabel("Z [m]")

    axis.grid()
    axis.set_aspect("equal")
    plt.legend(fontsize=5, loc="center left", bbox_to_anchor=(0.8, .5))
    plt.tight_layout()
    plt.savefig(graph_file_name)
    plt.show()


def plot(robot: Robot6DoF, thetas: np.ndarray, axis: figure.add_subplot, label: bool = True) -> None:
    """
    ロボットをプロット

    パラメータ
        robot: ロボット
        thetas: 回転角度
        axis: 3次元の描画軸
        label: 描画時のラベルの有無
    """
    all_link_pos = robot.forward_kinematics_all_link_pos(thetas)

    if label:
        axis.plot(all_link_pos[:, 0], all_link_pos[:, 1], all_link_pos[:, 2], linewidth=LINE_WIDTH,
                  label=f"theta1={np.rad2deg(thetas[0]):.1f} [deg], theta2={np.rad2deg(thetas[1]):.1f} [deg], theta3={np.rad2deg(thetas[2]):.1f} [deg]")
    else:
        axis.plot(all_link_pos[:, 0], all_link_pos[:, 1], all_link_pos[:, 2], linewidth=LINE_WIDTH)

    axis.scatter(all_link_pos[:, 0], all_link_pos[:, 1], all_link_pos[:, 2])


if __name__ == "__main__":
    # 本ファイルがメインで呼ばれた時の処理
    main()
