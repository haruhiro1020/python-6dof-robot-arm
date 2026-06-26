# メイン処理

# ライブラリの読み込み
import numpy as np                  # 数値計算

# 自作モジュールの読み込み
from constant import *              # 定数
from robot import Robot6DoF         # ロボットクラス
from animation import RRTRobotAnimation     # ロボットのアニメーション


N_MIDDLE = 101          # 始点姿勢から終点姿勢までの中間姿勢の数


def main() -> None:
    """
    メイン処理
    """
    # 6軸ロボットのリンク長
    links = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    # 6軸ロボットのインスタンスを作成
    robot = Robot6DoF(links)

    # 手先の位置は固定し，姿勢（向き）だけをなめらかに変えていく
    position = np.array([1.0, -1.0, 1.5])
    # 始点姿勢・終点姿勢（Z-Y-Xオイラー角 [rad]）
    start_euler = np.deg2rad(np.array([0,  0,  0]))
    end_euler   = np.deg2rad(np.array([90, 60, 30]))

    # 始点姿勢・終点姿勢の回転行列
    start_rotation = robot._rot.rot_from_zyx_euler(start_euler)
    end_rotation   = robot._rot.rot_from_zyx_euler(end_euler)

    # 各中間姿勢の関節角度を保存する
    all_link_thetas = np.zeros((N_MIDDLE, DIMENSION_6D))

    for i in range(N_MIDDLE):
        # 0 → 1 へ進む割合
        t = i / (N_MIDDLE - 1)
        # 1軸回転法（single axis rotation method）で始点姿勢から終点姿勢への中間姿勢を作る
        middle_rotation = robot._rot.intermediate_rot(start_rotation, end_rotation, t)
        # 中間姿勢をZ-Y-Xオイラー角へ戻す
        middle_euler = robot._rot.rot_to_zyx_euler(middle_rotation)
        # 「固定した位置 + 補間した姿勢」を目標にして，解析逆運動学で関節角度を求める
        target_pose = np.concatenate([position, middle_euler])
        all_link_thetas[i] = robot.inverse_kinematics(target_pose)

    # アニメーション作成（手先の向きが滑らかに変わる様子を矢印で表示する）
    robot_anime = RRTRobotAnimation()
    file_name = "orientation_trajectory_anime.gif"
    robot_anime.plot_animation(DIMENSION_6D, robot, all_link_thetas, None, file_name)


if __name__ == "__main__":
    # 本ファイルがメインで呼ばれた時の処理
    main()
