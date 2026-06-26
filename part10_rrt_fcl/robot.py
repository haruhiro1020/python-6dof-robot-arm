# ロボットアームの運動学を記載

# ライブラリの読み込み
import numpy as np

# サードパーティーの読み込み
import fcl                          # 干渉判定（物体どうしの衝突をチェックするライブラリ）

# 自作モジュールの読み込み
from constant import *              # 定数
from rotation import Rotation       # 回転行列


class Robot:
    """
    ロボットのベースクラス(抽象クラス)

    プロパティ
        _links(numpy.ndarray): ロボットのリンク長 [m]
        _rot(Rotation): 回転行列クラス
        _objects(list): 干渉物オブジェクト
        _manager(fcl.DynamicAABBTreeCollisionManager): 干渉判定クラス

    メソッド
        public
            forward_kinematics(): 順運動学 (ロボットの関節角度からロボットの手先位置を算出)
            inverse_kinematics(): 逆運動学 (ロボットの手先位置からロボットの関節角度を算出)
            forward_kinematics_all_link_pos(): 順運動学で全リンクの位置を取得
            update(): 角度を与えて，各リンクの直方体を更新する
            links(): _linksプロパティのゲッター
            manager(): _managerプロパティのゲッター

        protected
            _calc_homogeneous_matrix(): 同次変換行列の計算
    """
    # 定数の定義
    _DIMENSION_POSE  = DIMENSION_NONE       # 手先位置・姿勢の次元数
    _DIMENSION_THETA = DIMENSION_NONE       # 関節角度の次元数
    _DIMENSION_LINK  = DIMENSION_NONE       # リンク数

    _INITIAL_THETA   = 0.0                  # 初期回転角度 [rad]
    _HOMOGENEOUS_MAT_ELEMENT = 4            # 同次変換行列の次元数（4×4行列）
    _ROTATION_MAT_ELEMENT    = 3            # 回転行列の次元数（3×3行列）

    def __init__(self, links: np.ndarray) -> None:
        """
        コンストラクタ

        パラメータ
            links: ロボットのリンク長 [m]
        """
        if np.size(links) != self._DIMENSION_LINK:
            # リンクの本数が想定と違えばエラーにする
            raise ValueError(f"links's size is abnormal. correct is {self._DIMENSION_LINK}")

        # プロパティの初期化
        self._links = links
        self._rot = Rotation()
        self._objects = []
        self._manager = None

    @property
    def links(self) -> np.ndarray:
        """
        _linksプロパティのゲッター
        """
        return self._links

    @property
    def manager(self) -> fcl.DynamicAABBTreeCollisionManager:
        """
        _managerプロパティのゲッター
        """
        return self._manager

    def forward_kinematics(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学 (ロボットの関節角度からロボットの手先位置を算出)
        """
        raise NotImplementedError("forward_kinematics() is necessary override.")

    def inverse_kinematics(self, pose: np.ndarray) -> np.ndarray:
        """
        逆運動学 (ロボットの手先位置からロボットの関節角度を算出)
        """
        raise NotImplementedError("inverse_kinematics() is necessary override.")

    def forward_kinematics_all_link_pos(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学で全リンクの位置を取得
        """
        raise NotImplementedError("forward_kinematics_all_link_pos() is necessary override.")

    def update(self, thetas: np.ndarray) -> None:
        """
        角度を与えて，各リンクの直方体を更新する
        """
        raise NotImplementedError("update() is necessary override.")

    def _calc_homogeneous_matrix(self, thetas: np.ndarray) -> np.ndarray:
        """
        同次変換行列（Homogeneous Transformation Matrix：回転と平行移動を1つにまとめた4×4の行列）の計算

        パラメータ
            thetas: 関節角度 [rad]

        戻り値
            homogeneous_matrix: 全リンクの同次変換行列
        """
        if np.size(thetas) != self._DIMENSION_THETA:
            raise ValueError(f"thetas's size is abnormal. thetas's size is {np.size(thetas)}")

        homogeneous_matrix = np.zeros((self._DIMENSION_LINK, self._HOMOGENEOUS_MAT_ELEMENT, self._HOMOGENEOUS_MAT_ELEMENT))

        prev_homogeneous_matrix = np.eye(self._HOMOGENEOUS_MAT_ELEMENT)
        for i in range(self._DIMENSION_THETA):
            homogeneous_matrix[i, -1, -1] = 1
            rotation_matrix   = self._rot.rot(thetas[i], self._axes[i])
            relative_position = self._relative_positions[i].reshape(1, -1)
            homogeneous_matrix[i, :self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT] = rotation_matrix
            homogeneous_matrix[i, :self._ROTATION_MAT_ELEMENT,  self._ROTATION_MAT_ELEMENT] = relative_position
            homogeneous_matrix[i] = np.dot(prev_homogeneous_matrix, homogeneous_matrix[i])
            prev_homogeneous_matrix = homogeneous_matrix[i]

        return homogeneous_matrix


class Robot6DoF(Robot):
    """
    6軸ロボットクラス

    プロパティ
        _links(numpy.ndarray): ロボットのリンク長
        _rot(Rotation): 回転行列クラス
        _axes(list): 関節の回転軸
        _relative_positions(numpy.ndarray): 全関節0のときの各リンク間の相対位置

    メソッド
        public
            forward_kinematics(): 順運動学 (ロボットの関節角度からロボットの手先位置を算出)
            inverse_kinematics(): 逆運動学 (ロボットの手先位置からロボットの関節角度を算出)
            forward_kinematics_all_link_pos(): 順運動学で全リンクの位置を取得
            update(): 角度を与えて，各リンクの直方体を更新する
    """
    # 定数の定義（6軸なので，すべて6次元）
    _DIMENSION_POSE  = DIMENSION_6D         # 手先位置・姿勢の次元数（位置3 + 姿勢3）
    _DIMENSION_THETA = DIMENSION_6D         # 関節角度の次元数
    _DIMENSION_LINK  = DIMENSION_6D         # リンク数

    _DETERMINANT_THRESHOLD = 1e-4           # 行列式の閾値
    _THETA1_XY_THRESHOLD   = 1e-4           # theta1算出時のx, y閾値
    _BOX_WIDTH = 1e-2                       # 各リンクの幅を定義

    def __init__(self, links: np.ndarray) -> None:
        """
        コンストラクタ

        パラメータ
            links: ロボットのリンク長 [m]
        """
        # 親クラスの初期化
        super().__init__(links)
        self._objects = []

        # (全リンクの角度を0とした時の) 各リンク間の相対位置
        # 全関節0のとき，各リンクはz軸方向に積み上がる
        self._relative_positions = np.zeros((self._DIMENSION_LINK + 1, 3))
        self._relative_positions[0] = np.array([0, 0, 0])
        self._relative_positions[1] = np.array([0, 0, self._links[0]])
        self._relative_positions[2] = np.array([0, 0, self._links[1]])
        self._relative_positions[3] = np.array([0, 0, self._links[2]])
        self._relative_positions[4] = np.array([0, 0, self._links[3]])
        self._relative_positions[5] = np.array([0, 0, self._links[4]])
        self._relative_positions[6] = np.array([0, 0, self._links[5]])

        # 関節1，関節4，関節6は回転軸がz軸，関節2，関節3，関節5は回転軸がy軸である
        self._axes = [ROTATION_Z_AXIS, ROTATION_Y_AXIS, ROTATION_Y_AXIS, ROTATION_Z_AXIS, ROTATION_Y_AXIS, ROTATION_Z_AXIS]

        # 初期角度
        initial_thetas = np.zeros(self._DIMENSION_THETA)
        # 順運動学により，全リンクの位置を計算
        all_link_pose = self.forward_kinematics_all_link_pos(initial_thetas)

        # 1つ前のリンクの回転行列
        prev_rotation = np.eye(self._ROTATION_MAT_ELEMENT)

        # ロボットの各リンクを直方体として定義する（干渉判定用）
        for i in range(self._DIMENSION_THETA):
            rotation = self._rot.rot(initial_thetas[i], self._axes[i])
            rotation = np.dot(prev_rotation, rotation)
            center = (all_link_pose[i + 1, :DIMENSION_3D] - all_link_pose[i, :DIMENSION_3D]) / 2 + all_link_pose[i, :DIMENSION_3D]
            x, y, z = [self._BOX_WIDTH * 2, self._BOX_WIDTH * 2, self._links[i]]
            box = fcl.Box(x, y, z)
            translation = fcl.Transform(rotation, center)
            obj = fcl.CollisionObject(box, translation)
            self._objects.append(obj)
            prev_rotation = rotation

        # DynamicAABBTreeCollisionManager に登録
        self._manager = fcl.DynamicAABBTreeCollisionManager()
        self._manager.registerObjects(self._objects)
        self._manager.setup()

    def forward_kinematics(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学 (ロボットの関節角度からロボットの手先位置を算出)

        パラメータ
            thetas: ロボットの関節角度 [rad]

        戻り値
            pose: ロボットの手先位置・姿勢(Z-Y-Xオイラー角) [m] / [rad]
        """
        if np.size(thetas) != self._DIMENSION_THETA:
            raise ValueError(f"thetas's size is abnormal. thetas's size is {np.size(thetas)}")

        homogeneous_matrix = self._calc_homogeneous_matrix(thetas)

        final_link_matrix = homogeneous_matrix[-1]
        relative_pos = np.ones(self._HOMOGENEOUS_MAT_ELEMENT)
        relative_pos[:self._HOMOGENEOUS_MAT_ELEMENT - 1] = self._relative_positions[-1]
        pose = np.zeros(self._DIMENSION_POSE)
        pose[:DIMENSION_3D] = np.dot(final_link_matrix, relative_pos)[:DIMENSION_3D]
        zyx_euler = self._rot.rot_to_zyx_euler(final_link_matrix[:self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT])
        pose[DIMENSION_3D:] = zyx_euler

        return pose

    def inverse_kinematics(self, pose: np.ndarray, right: bool = False, front: bool = True, above: bool = True) -> np.ndarray:
        """
        逆運動学 (ロボットの手先位置からロボットの関節角度を算出・解析解)

        パラメータ
            pose: ロボットの手先位置([m])・姿勢([rad])
            right: 肘が右向きかどうか
            front: 正面かどうか
            above: 手首が上向きかどうか

        戻り値
            thetas: ロボットの関節角度 [rad]
        """
        if np.size(pose) != self._DIMENSION_POSE:
            raise ValueError(f"parameter pose's size is abnormal. pose's size is {np.size(pose)}")

        pos = pose[:DIMENSION_3D]
        zyx_euler = pose[DIMENSION_3D:]

        thetas = np.zeros(self._DIMENSION_THETA)

        thetas[:DIMENSION_3D] = self._inverse_kinematics_123(pos, zyx_euler, right=right, front=front)
        thetas[DIMENSION_3D:] = self._inverse_kinematics_456(zyx_euler, thetas[:DIMENSION_3D], above=above)

        return thetas

    def _inverse_kinematics_123(self, pos: np.ndarray, zyx_euler: np.ndarray, right: bool = False, front: bool = True) -> np.ndarray:
        """
        逆運動学で関節1, 2, 3を計算

        パラメータ
            pos: ロボットの手先位置 [m]
            zyx_euler: ロボットの手先姿勢(Z-Y-Xオイラー角) [rad]
            right: 肘が右向きどうか
            front: 正面かどうか

        戻り値
            theta123: ロボットの関節角度(関節1, 2, 3) [rad]
        """
        l1  = self._links[0]
        l2  = self._links[1]
        l34 = self._links[2] + self._links[3]
        l56 = self._links[4] + self._links[5]

        rotation = self._rot.rot_from_zyx_euler(zyx_euler)
        rotation_z = rotation[:, 2]

        pos5 = pos - rotation_z * l56
        px = pos5[0]
        py = pos5[1]
        pz = pos5[2]

        cos3 = ((px ** 2 + py ** 2 + (pz - l1) ** 2) - (l2 ** 2 + l34 ** 2)) / (2 * l2 * l34)
        if abs(cos3) > 1:
            raise ValueError(f"cos3 is abnormal. cos3 is {cos3}")

        if right:
            sin3 =  np.sqrt(1 - cos3 ** 2)
        else:
            sin3 = -np.sqrt(1 - cos3 ** 2)
        theta3 = np.arctan2(sin3, cos3)

        if abs(px) <= self._THETA1_XY_THRESHOLD and abs(py) <= self._THETA1_XY_THRESHOLD:
            theta1 = 0.0
        else:
            if front:
                theta1 = np.arctan2( py,  px)
            else:
                theta1 = np.arctan2(-py, -px)

        element1 = l2  + l34 * cos3
        element2 = l34 * sin3
        matrix = np.array([[ element1, element2],
                           [-element2, element1]])

        det = np.linalg.det(matrix)
        if abs(det) <= self._DETERMINANT_THRESHOLD:
            raise ValueError(f"det is abnormal. det is {det}")

        position = np.array([np.sqrt(px ** 2 + py ** 2), pz - l1])

        sin2_cos2 = np.dot(np.linalg.inv(matrix), position)
        theta2 = np.arctan2(sin2_cos2[0], sin2_cos2[1])

        theta123 = np.array([theta1, theta2, theta3])

        return theta123

    def _inverse_kinematics_456(self, zyx_euler: np.ndarray, theta123: np.ndarray, above: bool = True) -> np.ndarray:
        """
        逆運動学で関節4, 5, 6を計算

        パラメータ
            zyx_euler: ロボットの手先姿勢(Z-Y-Xオイラー角) [rad]
            theta123: 関節1, 2, 3の角度 [rad]
            above: 手首が上かどうか

        戻り値
            theta456: ロボットの関節角度(関節4, 5, 6) [rad]
        """
        thetas = np.zeros(self._DIMENSION_THETA)
        thetas[:DIMENSION_3D] = theta123

        rot_we = self._rot.rot_from_zyx_euler(zyx_euler)

        homogeneous_matrix = self._calc_homogeneous_matrix(thetas)
        rot_w3 = homogeneous_matrix[2, :self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT]

        rot_36 = np.dot(rot_w3.T, rot_we)

        theta456 = self._rot.rot_to_zyz_euler(rot_36, above)

        return theta456

    def forward_kinematics_all_link_pos(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学で全リンクの位置を取得 (グラフの描画で使用する)

        パラメータ
            thetas: ロボットの関節角度 [rad]

        戻り値
            all_link_pose: ロボットの全リンク位置 (位置 + 姿勢) [m] + [rad]
        """
        if np.size(thetas) != self._DIMENSION_THETA:
            raise ValueError(f"thetas's size is abnormal. thetas's size is {np.size(thetas)}")

        homogeneous_matrix = self._calc_homogeneous_matrix(thetas)

        all_link_pose = np.zeros((self._DIMENSION_LINK + 1, self._DIMENSION_POSE))
        for i, matrix in enumerate(homogeneous_matrix):
            all_link_pose[i, :DIMENSION_3D] = matrix[:self._ROTATION_MAT_ELEMENT, self._ROTATION_MAT_ELEMENT].reshape(1, -1)
            zyx_euler = self._rot.rot_to_zyx_euler(matrix[:self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT])
            all_link_pose[i, DIMENSION_3D:] = zyx_euler

        pos = np.ones(self._HOMOGENEOUS_MAT_ELEMENT)
        pos[:DIMENSION_3D] = self._relative_positions[-1]
        all_link_pose[-1, :DIMENSION_3D] = np.dot(homogeneous_matrix[-1], pos)[:DIMENSION_3D].reshape(1, -1)
        zyx_euler = self._rot.rot_to_zyx_euler(homogeneous_matrix[-1, :self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT])
        all_link_pose[-1, DIMENSION_3D:] = zyx_euler

        return all_link_pose

    def update(self, thetas: np.ndarray) -> None:
        """
        角度を与えて，各リンクの直方体を更新する（干渉判定の物体を最新の姿勢に合わせる）

        パラメータ
            thetas: ロボットの関節角度 [rad]
        """
        if np.size(thetas) != self._DIMENSION_THETA:
            raise ValueError(f"thetas's size is abnormal. thetas's size is {np.size(thetas)}")

        all_link_pose = self.forward_kinematics_all_link_pos(thetas)

        for i in range(self._DIMENSION_THETA):
            rotation = self._rot.rot_from_zyx_euler(all_link_pose[i, DIMENSION_3D:])
            center = (all_link_pose[i + 1, :DIMENSION_3D] - all_link_pose[i, :DIMENSION_3D]) / 2 + all_link_pose[i, :DIMENSION_3D]
            translation = fcl.Transform(rotation, center)
            self._objects[i].setTransform(translation)

        self._manager.update()
