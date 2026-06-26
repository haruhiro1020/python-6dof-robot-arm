# オイラー角による姿勢補間（比較対象その1：旧・直交空間RRTのPOSITIONモードと同じやり方）
#
# Z-Y-Xオイラー角の3成分をそのまま線形補間する素朴な方法。
# 実装は簡単だが，ジンバルロック（gimbal lock：ある姿勢で軸が重なり1自由度を失う現象）付近では
# 同じ「向きの変化量」でもオイラー角の数値が急に動くため，回転の速さがガタつきやすい。

# ライブラリの読み込み
import numpy as np

# 自作モジュールの読み込み
from rotation import Rotation       # 回転行列・クォータニオン


def euler_interpolate(start_euler: np.ndarray, end_euler: np.ndarray, n_divided: int) -> list:
    """
    Z-Y-Xオイラー角の線形補間で，始点姿勢から終点姿勢までの回転行列列を作成

    パラメータ
        start_euler: 始点姿勢のZ-Y-Xオイラー角 [rad]
        end_euler: 終点姿勢のZ-Y-Xオイラー角 [rad]
        n_divided: 分割数（補間ステップ数）

    戻り値
        rotations: 各ステップの回転行列 (3 * 3行列) のリスト
    """
    rot = Rotation()
    rotations = []

    for i in range(n_divided + 1):
        # 0 ~ 1 の割合
        t = i / n_divided
        # オイラー角の各成分をそのまま線形補間する
        euler = (1 - t) * start_euler + t * end_euler
        rotations.append(rot.rot_from_zyx_euler(euler))

    return rotations
