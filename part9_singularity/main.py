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
    # レーベンバーグ・マルカート法の実装有無（True: 特異点対応あり / False: 対策なし）
    levenberg = True
    # levenberg = False

    # 6軸ロボットのリンク長
    links = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    # 6軸ロボットのインスタンスを作成
    robot = Robot6DoF(links, levenberg=levenberg)

    # 始点 (位置(x, y, z), 姿勢(Z-Y-Xオイラー角))。通常の姿勢
    start_pos = np.array([1.0, -1.0, 1.0, 0, 0, 0])
    # 終点。腕がまっすぐ真上に伸びきった特異点（伸びきり特異点。リンク長の合計 z=3.3 で腕が伸びきり，ヤコビ行列が特異になる）
    end_pos   = np.array([0.0, 0.0, 3.3, 0, 0, 0])

    try:
        # 始点の関節角度を解析逆運動学で求める
        start_theta = robot.inverse_kinematics(start_pos)
    except Exception:
        # 逆運動学の解が存在しない (始点が異常な値)
        raise ValueError("please start_pos is change. pos is singularity")

    # 微分逆運動学（数値解）で始点から特異点付近へ少しずつ近づける
    target_theta = robot.differential_inverse_kinematics(start_theta, end_pos)

    # アニメーション作成（収束の途中経過を表示する）
    robot_anime = RRTRobotAnimation()
    file_name = "singularity_robot_anime.gif"
    robot_anime.plot_animation(DIMENSION_6D, robot, np.array(robot.jacobi_thetas), None, file_name)


if __name__ == "__main__":
    # 本ファイルがメインで呼ばれた時の処理
    main()
