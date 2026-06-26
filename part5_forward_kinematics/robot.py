# ロボットアームの運動学を記載

# ライブラリの読み込み
import numpy as np

# 自作モジュールの読み込み
from constant import *              # 定数
from rotation import Rotation       # 回転行列


class Robot:
    """
    ロボットのベースクラス(抽象クラス)

    プロパティ
        _links(numpy.ndarray): ロボットのリンク長 [m]
        _rot(Rotation): 回転行列クラス

    メソッド
        public
            forward_kinematics(): 順運動学 (ロボットの関節角度からロボットの手先位置を算出)
            forward_kinematics_all_link_pos(): 順運動学で全リンクの位置を取得
            links(): _linksプロパティのゲッター

        protected
            _calc_homogeneous_matrix(): 同次変換行列の計算
    """
    # 定数の定義（土台では未定義にしておき，子クラスで上書きする）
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

    @property
    def links(self) -> np.ndarray:
        """
        _linksプロパティのゲッター
        """
        return self._links

    def forward_kinematics(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学 (ロボットの関節角度からロボットの手先位置を算出)

        パラメータ
            thetas: ロボットの関節角度 [rad]

        戻り値
            pose: ロボットの手先位置 (位置 + 姿勢) [m] + [rad]
        """
        raise NotImplementedError("forward_kinematics() is necessary override.")

    def forward_kinematics_all_link_pos(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学で全リンクの位置を取得

        パラメータ
            thetas: ロボットの関節角度 [rad]

        戻り値
            all_link_pose: ロボットの全リンク位置 (位置 + 姿勢) [m] + [rad]
        """
        raise NotImplementedError("forward_kinematics_all_link_pos() is necessary override.")

    def _calc_homogeneous_matrix(self, thetas: np.ndarray) -> np.ndarray:
        """
        同次変換行列（Homogeneous Transformation Matrix：回転と平行移動を1つにまとめた4×4の行列）の計算

        パラメータ
            thetas: 関節角度 [rad]

        戻り値
            homogeneous_matrix: 全リンクの同次変換行列
        """
        # パラメータの次元数を確認
        if np.size(thetas) != self._DIMENSION_THETA:
            raise ValueError(f"thetas's size is abnormal. thetas's size is {np.size(thetas)}")

        homogeneous_matrix = np.zeros((self._DIMENSION_LINK, self._HOMOGENEOUS_MAT_ELEMENT, self._HOMOGENEOUS_MAT_ELEMENT))

        # 1リンク前の同次変換行列（最初は単位行列＝基準座標）
        prev_homogeneous_matrix = np.eye(self._HOMOGENEOUS_MAT_ELEMENT)
        for i in range(self._DIMENSION_THETA):
            # 4行4列の要素を1に更新
            homogeneous_matrix[i, -1, -1] = 1
            # 回転行列の計算
            rotation_matrix   = self._rot.rot(thetas[i], self._axes[i])
            # リンク間の相対位置を取得
            relative_position = self._relative_positions[i].reshape(1, -1)
            # 同次変換行列に回転行列を保存
            homogeneous_matrix[i, :self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT] = rotation_matrix
            # 同次変換行列に相対位置を保存
            homogeneous_matrix[i, :self._ROTATION_MAT_ELEMENT,  self._ROTATION_MAT_ELEMENT] = relative_position
            # 1リンク前の同次変換行列と組み合わせる（行列の積で根元から手先へ繋ぐ）
            homogeneous_matrix[i] = np.dot(prev_homogeneous_matrix, homogeneous_matrix[i])
            # 1リンク前の同次変換行列の更新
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
            forward_kinematics_all_link_pos(): 順運動学で全リンクの位置を取得
    """
    # 定数の定義（6軸なので，すべて6次元）
    _DIMENSION_POSE  = DIMENSION_6D         # 手先位置・姿勢の次元数（位置3 + 姿勢3）
    _DIMENSION_THETA = DIMENSION_6D         # 関節角度の次元数
    _DIMENSION_LINK  = DIMENSION_6D         # リンク数

    def __init__(self, links: np.ndarray) -> None:
        """
        コンストラクタ

        パラメータ
            links: ロボットのリンク長 [m]
        """
        # 親クラスの初期化
        super().__init__(links)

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

    def forward_kinematics(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学 (ロボットの関節角度からロボットの手先位置を算出)

        パラメータ
            thetas: ロボットの関節角度 [rad]

        戻り値
            pose: ロボットの手先位置・姿勢(Z-Y-Xオイラー角) [m] / [rad]
        """
        # パラメータの次元数を確認
        if np.size(thetas) != self._DIMENSION_THETA:
            raise ValueError(f"thetas's size is abnormal. thetas's size is {np.size(thetas)}")

        # 同次変換行列(6 * 4 * 4)を計算する
        homogeneous_matrix = self._calc_homogeneous_matrix(thetas)

        # 最終リンクの同次変換行列(最終リンク座標の位置・姿勢)より，手先位置を計算する
        final_link_matrix = homogeneous_matrix[self._DIMENSION_LINK - 1]
        # 最終リンクから手先位置までの相対位置(4ベクトル)を定義
        relative_pos = np.ones(self._HOMOGENEOUS_MAT_ELEMENT)
        relative_pos[:self._HOMOGENEOUS_MAT_ELEMENT - 1] = self._relative_positions[-1]
        # 手先位置(x, y, z)・姿勢(Z-Y-Xオイラー角)を保存する
        pose = np.zeros(self._DIMENSION_POSE)
        # 手先位置(x, y, z)を保存
        pose[:DIMENSION_3D] = np.dot(final_link_matrix, relative_pos)[:DIMENSION_3D]
        # 最終リンクの回転行列からZ-Y-Xオイラー角を計算
        zyx_euler = self._rot.rot_to_zyx_euler(final_link_matrix[:self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT])
        # 手先姿勢を保存(手先姿勢は最終リンクと同じ姿勢と仮定する)
        pose[DIMENSION_3D:] = zyx_euler

        return pose

    def forward_kinematics_all_link_pos(self, thetas: np.ndarray) -> np.ndarray:
        """
        順運動学で全リンクの位置を取得 (グラフの描画で使用する)

        パラメータ
            thetas: ロボットの関節角度 [rad]

        戻り値
            all_link_pose: ロボットの全リンク位置 (位置 + 姿勢) [m] + [rad]
        """
        # パラメータの次元数を確認
        if np.size(thetas) != self._DIMENSION_THETA:
            raise ValueError(f"thetas's size is abnormal. thetas's size is {np.size(thetas)}")

        # 同次変換行列(6 * 4 * 4)を計算する
        homogeneous_matrix = self._calc_homogeneous_matrix(thetas)

        # 全リンクの座標系の原点を取得
        all_link_pose = np.zeros((self._DIMENSION_LINK + 1, self._DIMENSION_POSE))
        for i, matrix in enumerate(homogeneous_matrix):
            # 同次変換行列から位置を取得
            all_link_pose[i, :DIMENSION_3D] = matrix[:self._ROTATION_MAT_ELEMENT, self._ROTATION_MAT_ELEMENT].reshape(1, -1)
            # 同次変換行列から回転行列を取得して，Z-Y-Xオイラー角に変換する
            zyx_euler = self._rot.rot_to_zyx_euler(matrix[:self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT])
            all_link_pose[i, DIMENSION_3D:] = zyx_euler

        # 最後のリンクの座標系の原点から，手先の位置を計算する
        pos = np.ones(self._HOMOGENEOUS_MAT_ELEMENT)
        pos[:DIMENSION_3D] = self._relative_positions[-1]
        all_link_pose[-1, :DIMENSION_3D] = np.dot(homogeneous_matrix[-1], pos)[:DIMENSION_3D].reshape(1, -1)
        # 手先姿勢は最終リンクの姿勢と一致していると考え，最終リンクの回転行列をZ-Y-Xオイラー角に変換する
        zyx_euler = self._rot.rot_to_zyx_euler(homogeneous_matrix[-1, :self._ROTATION_MAT_ELEMENT, :self._ROTATION_MAT_ELEMENT])
        all_link_pose[-1, DIMENSION_3D:] = zyx_euler

        return all_link_pose
