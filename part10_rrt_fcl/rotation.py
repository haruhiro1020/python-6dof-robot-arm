# 回転行列の定義

# 標準ライブラリの読み込み
import numpy as np


# 自作モジュールの読み込み
from constant import *      # 定数


class Rotation:
    """
    回転行列クラス（座標や姿勢を回転させる3×3行列をまとめて扱う）
    """
    _PITCH_THRESHOLD = 1e-4         # ピッチ角の閾値（ジンバルロック付近かどうかの判定に使う）
    _ZERO_NEAR = 1e-4               # 0近傍の閾値
    _EPSILON   = 1e-5               # 微小値

    _ROT_MAX_VALUE =  1.0           # 回転行列の最大値
    _ROT_MIN_VALUE = -1.0           # 回転行列の最小値

    def _rot_x(self, theta: float) -> np.ndarray:
        """
        x軸方向にtheta[rad]回転させる回転行列

        パラメータ
            theta: 回転角度 [rad]

        戻り値
            rotation: 回転行列
        """
        rotation = np.array([[1, 0,              0            ],
                             [0, np.cos(theta), -np.sin(theta)],
                             [0, np.sin(theta),  np.cos(theta)]])

        return rotation

    def _rot_y(self, theta: float) -> np.ndarray:
        """
        y軸方向にtheta[rad]回転させる回転行列

        パラメータ
            theta: 回転角度 [rad]

        戻り値
            rotation: 回転行列
        """
        rotation = np.array([[ np.cos(theta), 0, np.sin(theta)],
                             [ 0,             1, 0            ],
                             [-np.sin(theta), 0, np.cos(theta)]])

        return rotation

    def _rot_z(self, theta: float) -> np.ndarray:
        """
        z軸方向にtheta[rad]回転させる回転行列

        パラメータ
            theta: 回転角度 [rad]

        戻り値
            rotation: 回転行列
        """
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0],
                             [np.sin(theta),  np.cos(theta), 0],
                             [0,              0,             1]])

        return rotation

    def rot(self, theta: float, axis: str) -> np.ndarray:
        """
        回転軸に応じた回転行列の取得

        パラメータ
            theta: 回転角度 [rad]
            axis: 回転軸

        戻り値
            rotation: 回転行列
        """
        if axis == ROTATION_X_AXIS:
            # 回転軸がx軸
            rotation = self._rot_x(theta)
        elif axis == ROTATION_Y_AXIS:
            # 回転軸がy軸
            rotation = self._rot_y(theta)
        elif axis == ROTATION_Z_AXIS:
            # 回転軸がz軸
            rotation = self._rot_z(theta)
        elif axis == ROTATION_X_NEGATIVE_AXIS:
            # 回転軸がx軸だが，逆回転
            rotation = self._rot_x(-theta)
        elif axis == ROTATION_Y_NEGATIVE_AXIS:
            # 回転軸がy軸だが，逆回転
            rotation = self._rot_y(-theta)
        elif axis == ROTATION_Z_NEGATIVE_AXIS:
            # 回転軸がz軸だが，逆回転
            rotation = self._rot_z(-theta)
        else:
            # 異常
            raise ValueError(f"axis is abnormal. now is {axis}")

        return rotation

    def rot_from_zyx_euler(self, euler: np.ndarray) -> np.ndarray:
        """
        Z(theta1)-Y(theta2)-X(theta3)オイラー角（3つの軸まわりの回転角で姿勢を表す方法）による回転行列の計算

        パラメータ
            euler: Z(theta1)-Y(theta2)-X(theta3)オイラー角 [rad]

        戻り値
            rotation: 回転行列
        """
        # 引数を分解する
        theta1 = euler[0]
        theta2 = euler[1]
        theta3 = euler[2]

        # 各軸まわりの回転行列を計算
        rot_z = self._rot_z(theta1)
        rot_y = self._rot_y(theta2)
        rot_x = self._rot_x(theta3)

        # Z→Y→X軸の順番に回転させた時の回転行列を計算
        rotation = np.dot(rot_z, rot_y)
        rotation = np.dot(rotation, rot_x)

        return rotation

    def rot_to_zyx_euler(self, rotation: np.ndarray, y_cos_plus: bool = True) -> np.ndarray:
        """
        回転行列からZ(theta1)-Y(theta2)-X(theta3)オイラー角を取得

        パラメータ
            rotation: 回転行列
            y_cos_plus: Y(theta2)を+にするか

        戻り値
            euler: Z(theta1)-Y(theta2)-X(theta3)オイラー角 [rad]
        """
        # 引数の確認
        if rotation.shape != (3, 3):
            # 回転行列ではない
            raise ValueError(f"rotation's shape is abnormal. rotation's shape is {rotation.shape}")

        r11, r12, r13 = rotation[0, :]
        r21, r22, r23 = rotation[1, :]
        r31, r32, r33 = rotation[2, :]

        theta2_sin = -r31
        if y_cos_plus:
            theta2_cos =  np.sqrt(r32 ** 2 + r33 ** 2)
        else:
            theta2_cos = -np.sqrt(r32 ** 2 + r33 ** 2)
        theta2 = np.arctan2(theta2_sin, theta2_cos)

        if abs(theta2 - np.pi / 2) <= self._PITCH_THRESHOLD:
            theta1 = 0.0
            theta3 = -np.arctan2(r23, r13)
        elif abs(theta2 + np.pi / 2) <= self._PITCH_THRESHOLD:
            theta1 = 0.0
            theta3 = np.arctan2(-r23, -r13)
        else:
            theta1 = np.arctan2(r21, r11)
            theta3 = np.arctan2(r32, r33)

        euler = np.array([theta1, theta2, theta3])

        return euler

    def rot_to_quaternion(self, rotation: np.ndarray) -> np.ndarray:
        """
        回転行列から単位クォータニオン(quaternion：回転を4つの数(w, x, y, z)で表す方法。四元数とも呼ぶ)を計算

        パラメータ
            rotation: 回転行列 (3 * 3行列)

        戻り値
            quaternion: 単位クォータニオン [w, x, y, z]
        """
        if rotation.shape != (3, 3):
            raise ValueError(f"rotation's shape is abnormal. rotation's shape is {rotation.shape}")

        r = rotation
        trace = np.trace(r)

        # 数値的に安定なように、最も大きい成分を基準に4つの数を取り出す
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2       # s = 4w
            w = 0.25 * s
            x = (r[2, 1] - r[1, 2]) / s
            y = (r[0, 2] - r[2, 0]) / s
            z = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2   # s = 4x
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2   # s = 4y
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2   # s = 4z
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s

        quaternion = np.array([w, x, y, z])
        # 数値誤差を吸収するため単位長に正規化する
        quaternion = quaternion / np.linalg.norm(quaternion)

        return quaternion

    def quaternion_to_rot(self, quaternion: np.ndarray) -> np.ndarray:
        """
        単位クォータニオンから回転行列を計算

        パラメータ
            quaternion: クォータニオン [w, x, y, z]

        戻り値
            rotation: 回転行列 (3 * 3行列)
        """
        # 念のため単位長に正規化してから使う
        q = quaternion / np.linalg.norm(quaternion)
        w, x, y, z = q

        r11 = 1 - 2 * (y ** 2 + z ** 2)
        r12 = 2 * (x * y - w * z)
        r13 = 2 * (x * z + w * y)
        r21 = 2 * (x * y + w * z)
        r22 = 1 - 2 * (x ** 2 + z ** 2)
        r23 = 2 * (y * z - w * x)
        r31 = 2 * (x * z - w * y)
        r32 = 2 * (y * z + w * x)
        r33 = 1 - 2 * (x ** 2 + y ** 2)

        rotation = np.array([[r11, r12, r13],
                             [r21, r22, r23],
                             [r31, r32, r33]])

        return rotation

    def slerp(self, q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
        """
        球面線形補間 (SLERP：Spherical Linear Interpolation。2つの姿勢クォータニオンの最短経路を一定の速さでたどる補間) による中間姿勢クォータニオンを計算

        パラメータ
            q0: 始点姿勢のクォータニオン [w, x, y, z]
            q1: 終点姿勢のクォータニオン [w, x, y, z]
            t: 終点姿勢への割合 (0 ~ 1)

        戻り値
            quaternion: 割合tの中間姿勢クォータニオン [w, x, y, z]
        """
        if t < 0 or t > 1:
            raise ValueError(f"t is abnormal. t's range is 0 to 1. t is {t}")

        # 単位長にそろえる
        q0 = q0 / np.linalg.norm(q0)
        q1 = q1 / np.linalg.norm(q1)

        # クォータニオンの内積(2つの姿勢の近さを表す。cosで考えられる)
        dot = np.dot(q0, q1)
        # 二重被覆(qと-qは同じ向き)対策：内積が負なら片方を反転して最短側を取る
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        dot = np.clip(dot, self._ROT_MIN_VALUE, self._ROT_MAX_VALUE)

        # 2姿勢がほぼ同一だと sin が0に近づき割り算が不安定なため、線形補間で代用する
        if dot > 1.0 - self._ZERO_NEAR:
            quaternion = q0 + t * (q1 - q0)
            return quaternion / np.linalg.norm(quaternion)

        # 2姿勢のなす角(球面上の最短経路の角度)
        theta = np.arccos(dot)
        sin_theta = np.sin(theta)
        # 一定の速さで角度を進めるための重み
        s0 = np.sin((1 - t) * theta) / sin_theta
        s1 = np.sin(t * theta) / sin_theta

        quaternion = s0 * q0 + s1 * q1

        return quaternion

    def rot_to_zyz_euler(self, rotation: np.ndarray, y_plus: bool = True) -> np.ndarray:
        """
        回転行列からZ(theta1)-Y(theta2)-Z(theta3)オイラー角を取得（球面手首の関節4,5,6を解くのに使う）

        パラメータ
            rotation: 回転行列
            y_plus: Y(theta2)を+にするか

        戻り値
            euler: Z(theta1)-Y(theta2)-Z(theta3)オイラー角 [rad]
        """
        if rotation.shape != (3, 3):
            raise ValueError(f"rotation's shape is abnormal. rotation's shape is {rotation.shape}")

        r11, r12, r13 = rotation[0, :]
        r21, r22, r23 = rotation[1, :]
        r31, r32, r33 = rotation[2, :]

        y_cos = r33
        if y_plus:
            y_sin =  np.sqrt(r31 ** 2 + r32 ** 2)
        else:
            y_sin = -np.sqrt(r31 ** 2 + r32 ** 2)
        theta2 = np.arctan2(y_sin, y_cos)

        if abs(r33 - 1) <= self._ZERO_NEAR:
            theta1 = 0.0
            theta3 = np.arctan2(r21, r11)
        elif abs(r33 + 1) <= self._ZERO_NEAR:
            theta1 = 0.0
            theta3 = -np.arctan2(-r21, -r11)
        else:
            theta3 = np.arctan2(r32 / y_sin, -r31 / y_sin)
            theta1 = np.arctan2(r23 / y_sin, r13 / y_sin)

        euler = np.array([theta1, theta2, theta3])

        return euler
