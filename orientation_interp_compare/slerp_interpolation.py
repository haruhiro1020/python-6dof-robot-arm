# SLERPによる姿勢補間（比較対象その2：新・直交空間RRTのPOSITIONモードと同じやり方）
#
# 始点・終点の姿勢をクォータニオン(quaternion：回転を4つの数(w, x, y, z)で表す方法。四元数とも呼ぶ)に変換し，
# SLERP（球面線形補間：2姿勢の最短経路を一定の速さでたどる補間）で間をつなぐ方法。
# 回転の速さが一定になるため，ジンバルロック付近でも向きが滑らかに変わる。

# ライブラリの読み込み
import numpy as np

# 自作モジュールの読み込み
from rotation import Rotation       # 回転行列・クォータニオン


def slerp_interpolate(start_euler: np.ndarray, end_euler: np.ndarray, n_divided: int) -> list:
    """
    クォータニオンのSLERPで，始点姿勢から終点姿勢までの回転行列列を作成

    パラメータ
        start_euler: 始点姿勢のZ-Y-Xオイラー角 [rad]
        end_euler: 終点姿勢のZ-Y-Xオイラー角 [rad]
        n_divided: 分割数（補間ステップ数）

    戻り値
        rotations: 各ステップの回転行列 (3 * 3行列) のリスト
    """
    rot = Rotation()

    # 始点・終点姿勢をオイラー角 → 回転行列 → クォータニオンへ変換しておく
    q0 = rot.rot_to_quaternion(rot.rot_from_zyx_euler(start_euler))
    q1 = rot.rot_to_quaternion(rot.rot_from_zyx_euler(end_euler))

    rotations = []
    for i in range(n_divided + 1):
        # 0 ~ 1 の割合
        t = i / n_divided
        # クォータニオンをSLERPで補間し，回転行列に戻す
        q = rot.slerp(q0, q1, t)
        rotations.append(rot.quaternion_to_rot(q))

    return rotations
