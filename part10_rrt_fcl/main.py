# メイン処理

# ライブラリの読み込み
import numpy as np                  # 数値計算

# 自作モジュールの読み込み
from constant import *              # 定数
from robot import Robot6DoF         # ロボットクラス
from animation import RRTRobotAnimation     # ロボットのアニメーション
from rrt import RRTRobot            # 経路生成
from environment import Robot3DEnv  # 経路生成の環境
from rotation import Rotation       # 回転行列・クォータニオン


def euler_pose_to_quaternion_node(rot: Rotation, euler_pose: np.ndarray) -> np.ndarray:
    """
    オイラー角のpose(位置3 + Z-Y-Xオイラー角3)を，直交空間RRT用のノード(位置3 + クォータニオン4)へ変換

    パラメータ
        rot: 回転行列・クォータニオンクラス
        euler_pose: [x, y, z, theta1, theta2, theta3]

    戻り値
        node: [x, y, z, qw, qx, qy, qz]
    """
    position   = euler_pose[:DIMENSION_3D]
    rotation   = rot.rot_from_zyx_euler(euler_pose[DIMENSION_3D:])
    quaternion = rot.rot_to_quaternion(rotation)
    node = np.concatenate([position, quaternion])

    return node


def quaternion_node_to_euler_pose(rot: Rotation, node: np.ndarray) -> np.ndarray:
    """
    直交空間RRTのノード(位置3 + クォータニオン4)を，逆運動学用のpose(位置3 + Z-Y-Xオイラー角3)へ変換

    パラメータ
        rot: 回転行列・クォータニオンクラス
        node: [x, y, z, qw, qx, qy, qz]

    戻り値
        euler_pose: [x, y, z, theta1, theta2, theta3]
    """
    position  = node[:DIMENSION_3D]
    rotation  = rot.quaternion_to_rot(node[DIMENSION_3D:])
    zyx_euler = rot.rot_to_zyx_euler(rotation)
    euler_pose = np.concatenate([position, zyx_euler])

    return euler_pose


def main() -> None:
    """
    メイン処理
    """
    # 6軸ロボットのリンク長
    links = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
    # 6軸ロボットのインスタンスを作成
    robot = Robot6DoF(links)
    # 回転行列・クォータニオン変換クラス
    rot = Rotation()

    # 始点 (位置(x, y, z), 姿勢(Z-Y-Xオイラー角))
    start_pos = np.array([ 1.0, -1.0, 1.0, 0, 0,         0])
    # 終点
    end_pos   = np.array([-1.0,  1.0, 2.0, 0, np.pi / 3, 0])

    try:
        # 始点と終点の関節角度を逆運動学で求める
        start_theta = robot.inverse_kinematics(start_pos)
        end_theta   = robot.inverse_kinematics(end_pos)
    except Exception:
        # 逆運動学の解が存在しない (始点または終点が異常な値)
        raise ValueError("start_pos or end_pos cannot be solved (out of range or singularity).")

    # 直交空間(POSITION)RRTでは姿勢をクォータニオンで扱うため，始点・終点をノード(位置3 + クォータニオン4)に変換しておく
    start_node = euler_pose_to_quaternion_node(rot, start_pos)
    end_node   = euler_pose_to_quaternion_node(rot, end_pos)

    # 環境（球・直方体の障害物）
    environment = Robot3DEnv()
    # 補間の種類 (位置空間/関節空間)
    interpolations = [INTERPOLATION.JOINT, INTERPOLATION.POSITION]
    for interpolation in interpolations:
        # RRTによる経路生成
        rrt = RRTRobot()
        if interpolation == INTERPOLATION.POSITION:
            # 位置空間での経路生成の実行（位置3 + クォータニオン4 のノードで探索する）
            planning_result = rrt.planning(start_node,  end_node,  environment, robot, interpolation)
        else:
            # 関節空間での経路生成の実行
            planning_result = rrt.planning(start_theta, end_theta, environment, robot, interpolation)

        if not planning_result:
            # 経路生成の失敗
            return

        # アニメーション作成
        robot_anime = RRTRobotAnimation()

        if interpolation == INTERPOLATION.POSITION:
            # 位置空間による RRT 経路生成（経路の各ノードをオイラー角poseに戻し，逆運動学で関節角度に変換する）
            thetas = np.zeros((rrt.pathes.shape[0], DIMENSION_6D))
            for i, node in enumerate(rrt.pathes):
                euler_pose = quaternion_node_to_euler_pose(rot, node)
                theta = robot.inverse_kinematics(euler_pose)
                thetas[i] = theta
            file_name = "rrt_robot_pos_anime.gif"
            robot_anime.plot_animation(DIMENSION_6D, robot, thetas, environment, file_name)
        else:
            # 関節空間による RRT 経路生成
            file_name = "rrt_robot_joint_anime.gif"
            robot_anime.plot_animation(DIMENSION_6D, robot, rrt.pathes, environment, file_name)


if __name__ == "__main__":
    # 本ファイルがメインで呼ばれた時の処理
    main()
