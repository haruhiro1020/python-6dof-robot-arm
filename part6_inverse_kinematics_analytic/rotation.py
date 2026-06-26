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
