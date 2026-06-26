# メイン処理

# ライブラリの読み込み
import numpy as np                  # 数値計算

# 自作モジュールの読み込み
from constant import *              # 定数
from robot import Robot6DoF         # ロボットクラス
from animation import RRTRobotAnimation     # ロボットのアニメーション


def main() -> None:
    """
    メイン処理
    """
    # 6軸ロボットのリンク長
    links = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    # 6軸ロボットのインスタンスを作成
    robot = Robot6DoF(links)

    # 始点 (位置(x, y, z), 姿勢(Z-Y-Xオイラー角))
    start_pos = np.array([ 1.0, -1.0, 1.0, 0, 0,        0])
    # 終点
    end_pos   = np.array([-1.0,  1.0, 2.0, 0, np.pi / 2, 0])

    try:
        # 始点の関節角度を解析逆運動学で求める
        start_theta = robot.inverse_kinematics(start_pos)
    except Exception as e:
        # 逆運動学の解が存在しない (始点が異常な値)
        raise ValueError("please start_pos is change. pos is singularity")

    # 微分逆運動学（数値解）で始点から終点姿勢へ少しずつ近づける
    target_theta = robot.differential_inverse_kinematics(start_theta, end_pos)

    # アニメーション作成（収束の途中経過を表示する）
    robot_anime = RRTRobotAnimation()
    file_name = "jacobian_robot_pos_anime.gif"
    robot_anime.plot_animation(DIMENSION_6D, robot, np.array(robot.jacobi_thetas), None, file_name)


if __name__ == "__main__":
    # 本ファイルがメインで呼ばれた時の処理
    main()
