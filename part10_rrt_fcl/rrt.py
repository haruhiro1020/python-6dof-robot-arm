# 経路生成手法であるRRT (Rapidly-exploring Random Tree：ランダムにツリーを広げて経路を探索するアルゴリズム) の実装

# ライブラリの読み込み
# 型ヒントを文字列として扱い、未importのクラス名を型ヒントに書いてもエラーにしない設定
from __future__ import annotations

import numpy as np
import time

# 自作モジュールの読み込み
from constant import *              # 定数
from environment import Base3DEnv   # 環境
from rotation import Rotation       # 回転行列・クォータニオン


class Tree:
    """
    ツリークラス（探索の枝を保持する）

    プロパティ
        _nodes(numpy.ndarray): ノード
        _near_node_idx(int): _nodes内の最短ノードを保存している列番号

    メソッド
        public
            nodes(): _nodesプロパティのゲッター
            add_node(): ノードの追加
            get_near_node(): 最短距離のノードを取得
    """
    def __init__(self, near_node_idx: int) -> None:
        """
        コンストラクタ
        """
        self._nodes = []
        self._near_node_idx = near_node_idx

    @property
    def nodes(self) -> np.ndarray:
        """
        _nodesプロパティのゲッター
        """
        return self._nodes

    def reset(self) -> None:
        """
        データの初期化
        """
        if len(self._nodes) != 0:
            del self._nodes
        self._nodes = []

    def add_node(self, node: np.ndarray) -> None:
        """
        ノードの追加

        パラメータ
            node: ノード
        """
        if len(self._nodes) == 0:       # 初回だけ実行
            self._nodes = node
        else:
            self._nodes = np.append(self._nodes, node, axis=0)

    def _chk_node_exist(self) -> None:
        """
        ノードが存在するかの確認
        """
        if len(self._nodes) == 0:
            raise ValueError("self_nodes is not exist")

    def get_near_node(self, pos: np.ndarray) -> int:
        """
        最短距離のノードを取得

        パラメータ
            pos: 位置

        戻り値
            min_dist_idx: 最短距離のノード番号
        """
        self._chk_node_exist()

        nodes_pos  = self._nodes[:, :self._near_node_idx]
        difference = nodes_pos - pos
        distance   = np.linalg.norm(difference, axis=1)
        min_dist_idx = np.argmin(distance)

        return min_dist_idx

    def get_near_node_list(self, pos: np.ndarray, radius: float) -> list:
        """
        ノードと近傍ノードをリストで取得

        パラメータ
            pos: ノード位置
            radius: 半径

        戻り値
            near_node_list: 近傍ノードリスト
        """
        self._chk_node_exist()

        all_node_pos = self._nodes[:, :self._near_node_idx]
        difference   = all_node_pos - pos
        distance     = np.linalg.norm(difference, axis=1)

        near_node_list = [idx for idx, dist in enumerate(distance) if dist <= radius]

        return near_node_list


class RRTRobot:
    """
    RRTにロボットを追加したクラス

    プロパティ
        _pathes(numpy.ndarray): 始点から終点までの経路
        _start_tree(Tree): 始点ツリー
        _start_random_tree(Tree): ランダムな位置を保存した始点ツリー
        _strict_min_pos(numpy.ndarray): 探索の最小範囲
        _strict_max_pos(numpy.ndarray): 探索の最大範囲
        _environment(Base3DEnv): 経路生成したい環境
        _debug(bool): デバッグフラグ
        _robot(Robot): ロボットクラス
        _moving_value(float): 1回あたりの移動量 [rad] or [m]

    メソッド
        public
            planning(): 経路生成の実装
            pathes(): _pathesプロパティのゲッター
            start_tree(): _start_treeプロパティのゲッター
            start_random_tree(): _start_random_treeプロパティのゲッター
            strict_min_pos(): _strict_min_posプロパティのゲッター
            strict_max_pos(): _strict_max_posプロパティのゲッター
    """
    # ファイル名の定義
    _FILE_NAME_PATHES = "rrt_pathes.csv"
    _FILE_NAME_START_TREE = "rrt_start_tree.csv"
    _FILE_NAME_START_RANDOM_TREE = "rrt_start_random_tree.csv"

    # ツリーの要素番号を定義
    _NODE_NEAR_NODE_IDX = RRT_NEAR_NODE_IDX

    # 干渉判定の定義
    _DIVIDED_DISTANCE_POS   = 0.05      # 2点間を分割する際の基準距離 [m]
    _DIVIDED_DISTANCE_ANGLE = 0.05      # 2姿勢間を分割する際の基準角度 [rad] (POSITIONモードの姿勢SLERP用)
    _DIVIDED_DISTANCE_JOINT = 0.01      # 2点間を分割する際の基準距離 [rad]
    _INTERFERENCE_MARGIN    = 0.3       # 干渉物とのマージン (最短距離がマージンよりも小さかったら干渉ありとする) [m]

    # POSITIONモードの姿勢を測る重み（位置[m]と姿勢[rad]を1つの距離に合成するための係数）
    # SE(3)距離 = 位置のユークリッド距離 + _ORIENTATION_WEIGHT × 姿勢の測地線角度
    _ORIENTATION_WEIGHT = 0.5

    # 探索に関する定義
    _MOVING_VALUE_JOINT = 0.1         # 1回の移動量 [rad] (ロボットの関節空間)
    _MOVING_VALUE_POS   = 0.2         # 1回の移動量 [m] (ロボットの位置空間)
    _STRICT_PLANNING_ROB_JOINT = 1.5  # 探索範囲の制限 [rad] (ロボットの関節空間)
    _STRICT_PLANNING_ROB_POS   = 0.5  # 探索範囲の制限 [m] (ロボットの位置空間)

    _TIMEOUT_VALUE = 10         # タイムアウト時間 [second]
    _GOAL_SAMPLE_RATE = 0.1     # ランダムな値を取るときに，終点を選択する確率

    def __init__(self) -> None:
        """
        コンストラクタ
        """
        self._start_tree = Tree(self._NODE_NEAR_NODE_IDX)
        self._start_random_tree = Tree(self._NODE_NEAR_NODE_IDX)
        self._pathes = []
        self._environment = None
        self._debug = False
        self._robot = None
        self._interpolation = INTERPOLATION.JOINT
        self._moving_value  = self._MOVING_VALUE_JOINT
        # クォータニオン⇄回転行列・SLERPを使うための回転クラス（POSITIONモードで使用）
        self._rot = Rotation()

    @property
    def start_tree(self) -> Tree:
        """
        _start_treeプロパティのゲッター
        """
        return self._start_tree

    @property
    def start_random_tree(self) -> Tree:
        """
        _start_random_treeプロパティのゲッター
        """
        return self._start_random_tree

    @property
    def pathes(self) -> np.ndarray:
        """
        _pathesプロパティのゲッター
        """
        return self._pathes

    @property
    def strict_min_pos(self) -> np.ndarray:
        """
        _strict_min_posプロパティのゲッター
        """
        return self._strict_min_pos

    @property
    def strict_max_pos(self) -> np.ndarray:
        """
        _strict_max_posプロパティのゲッター
        """
        return self._strict_max_pos

    def _add_node_start_tree(self, pos: np.ndarray, random_pos: np.ndarray, near_node: int) -> None:
        """
        始点ツリーにノードを追加

        パラメータ
            pos: 位置
            random_pos: ランダムな位置
            near_node: 最短ノード
        """
        node = np.append(pos, near_node).reshape(1, -1)
        self._start_tree.add_node(node)

        if self._debug:
            random_node = np.append(random_pos, near_node).reshape(1, -1)
            self._start_random_tree.add_node(random_node)

    def _reset(self) -> None:
        """
        データの初期化
        """
        self._start_tree.reset()
        self._start_random_tree.reset()

        if len(self._pathes) != 0:
            del self._pathes
        self._pathes = []

        if self._environment is None:
            del self._environment
        self._environment = None

        if self._robot is None:
            del self._robot
        self._robot = None
        self._interpolation = INTERPOLATION.JOINT

    def _set_robot(self, robot: Robot, interpolation: INTERPOLATION) -> None:
        """
        経路生成したいロボット情報を設定

        パラメータ
            robot: ロボットクラス
            interpolation: 補間の種類 (関節補間/位置補間)
        """
        self._robot = robot
        if interpolation == INTERPOLATION.POSITION:
            self._interpolation = INTERPOLATION.POSITION
            self._moving_value  = self._MOVING_VALUE_POS
        else:
            self._interpolation = INTERPOLATION.JOINT
            self._moving_value  = self._MOVING_VALUE_JOINT

    def planning(self, start_pos: np.ndarray, end_pos: np.ndarray, environment: Base3DEnv, robot: Robot, interpolation: INTERPOLATION, debug: bool = False) -> bool:
        """
        経路生成

        パラメータ
            start_pos: 経路生成の始点
            end_pos: 経路生成の終点
            environment: 環境
            robot: ロボットクラス
            interpolation: 補間方法 (関節空間/位置空間)
            debug: デバッグフラグ

        戻り値
            result: True / False = 成功 / 失敗
        """
        result = False

        self._debug = debug
        self._reset()

        start_pos_dim = np.size(start_pos)
        end_pos_dim   = np.size(end_pos)
        if start_pos_dim != end_pos_dim:
            raise ValueError(f"start_pos_dim and end_pos_dim are not matched. start_pos_dim is {start_pos_dim}, end_pos_dim is {end_pos_dim}")

        self._dim = start_pos_dim

        self._environment = environment
        self._set_robot(robot, interpolation)

        if self._interference_pos(start_pos):
            raise ValueError("start_pos is interference. please change start_pos")

        if self._interference_pos(end_pos):
            raise ValueError("end_pos is interference. please change end_pos")

        self._add_node_start_tree(start_pos, start_pos, INITIAL_NODE_NEAR_NODE)
        self._strict_planning_pos(start_pos, end_pos)

        start_time = time.time()

        while True:
            random_pos = self._get_random_pos(end_pos)
            near_node = self._get_near_node(random_pos)
            near_node_pos = self._start_tree.nodes[near_node, :self._NODE_NEAR_NODE_IDX]
            new_pos = self._calc_new_pos(random_pos, near_node_pos)

            is_interference = self._line_interference(new_pos, near_node_pos)
            if not is_interference:
                self._add_node_start_tree(new_pos, random_pos, near_node)

                if self._chk_end_pos_dist(new_pos, end_pos):
                    result = True
                    break

            now_time = time.time()
            if now_time - start_time >= self._TIMEOUT_VALUE:
                break

        if result:
            self._fin_planning(start_pos, end_pos)
            self._save()

        return result

    def _quaternion_angle(self, q0: np.ndarray, q1: np.ndarray) -> float:
        """
        2つの単位クォータニオンがなす回転角度（球面上の最短経路の角度）を計算

        パラメータ
            q0: クォータニオン1 [w, x, y, z]
            q1: クォータニオン2 [w, x, y, z]

        戻り値
            angle: 2姿勢のなす角度 [rad] (0 ~ pi)
        """
        # 二重被覆(qと-qは同じ向き)対策として内積の絶対値を取り、最短側の角度を求める
        dot = abs(np.dot(q0, q1))
        dot = np.clip(dot, 0.0, 1.0)
        # クォータニオンの内積は cos(θ/2) に相当するため、角度は2倍にする
        angle = 2 * np.arccos(dot)

        return angle

    def _se3_distance(self, state1: np.ndarray, state2: np.ndarray) -> float:
        """
        POSITIONモードのノード間距離（SE(3)距離）を計算

        位置のユークリッド距離[m]と、姿勢の測地線角度[rad]を重み付きで合成する。
        （単位が異なる位置と姿勢を1つの距離にまとめるため，姿勢側に重みを掛ける）

        パラメータ
            state1: ノード1 [x, y, z, qw, qx, qy, qz]
            state2: ノード2 [x, y, z, qw, qx, qy, qz]

        戻り値
            distance: SE(3)距離
        """
        pos_dist = np.linalg.norm(state1[:DIMENSION_3D] - state2[:DIMENSION_3D])
        ori_angle = self._quaternion_angle(state1[DIMENSION_3D:], state2[DIMENSION_3D:])
        distance = pos_dist + self._ORIENTATION_WEIGHT * ori_angle

        return distance

    def _random_quaternion(self) -> np.ndarray:
        """
        SO(3)上で一様なランダム単位クォータニオンを生成（Shoemakeの方法）

        オイラー角を箱状に一様サンプリングすると姿勢が偏る（SO(3)非一様）ため，
        回転そのものが一様になるようにクォータニオンを直接サンプリングする。

        戻り値
            quaternion: 単位クォータニオン [w, x, y, z]
        """
        u1, u2, u3 = np.random.rand(DIMENSION_3D)
        quaternion = np.array([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
                               np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                               np.sqrt(u1)     * np.sin(2 * np.pi * u3),
                               np.sqrt(u1)     * np.cos(2 * np.pi * u3)])

        return quaternion

    def _pos_to_euler_pose(self, state: np.ndarray) -> np.ndarray:
        """
        POSITIONモードのノード(位置3 + クォータニオン4)を逆運動学用のpose(位置3 + Z-Y-Xオイラー角3)へ変換

        パラメータ
            state: ノード [x, y, z, qw, qx, qy, qz]

        戻り値
            pose: 逆運動学用のpose [x, y, z, theta1, theta2, theta3]
        """
        position   = state[:DIMENSION_3D]
        quaternion = state[DIMENSION_3D:]
        rotation   = self._rot.quaternion_to_rot(quaternion)
        zyx_euler  = self._rot.rot_to_zyx_euler(rotation)
        pose = np.concatenate([position, zyx_euler])

        return pose

    def _get_near_node(self, pos: np.ndarray) -> int:
        """
        最短距離のノードを取得（POSITIONモードはSE(3)距離，JOINTモードはユークリッド距離）

        パラメータ
            pos: 位置/関節

        戻り値
            near_node: 最短距離のノード番号
        """
        if self._interpolation == INTERPOLATION.POSITION:
            nodes_state = self._start_tree.nodes[:, :self._NODE_NEAR_NODE_IDX]
            distance = np.array([self._se3_distance(node_state, pos) for node_state in nodes_state])
            near_node = int(np.argmin(distance))
        else:
            near_node = self._start_tree.get_near_node(pos)

        return near_node

    def _line_interference(self, pos1: np.ndarray, pos2: np.ndarray) -> bool:
        """
        2点間の干渉チェック

        パラメータ
            pos1: 位置1/関節1
            pos2: 位置2/関節2

        戻り値
            is_interference: True / False = 干渉あり / 干渉なし
        """
        is_interference = False

        if self._interpolation == INTERPOLATION.POSITION:
            # 位置は直線，姿勢はSLERP（球面線形補間）で中間ノードを作って分割数を決める
            pos_dist  = np.linalg.norm(pos2[:DIMENSION_3D] - pos1[:DIMENSION_3D])
            ori_angle = self._quaternion_angle(pos1[DIMENSION_3D:], pos2[DIMENSION_3D:])
            # 位置・姿勢のどちらの変化が大きくても十分細かく刻めるよう，分割数の大きい方を採用する
            n_pos     = pos_dist  / self._DIVIDED_DISTANCE_POS
            n_ori     = ori_angle / self._DIVIDED_DISTANCE_ANGLE
            n_divided = max(int(max(n_pos, n_ori)), 1)

            for i in range(n_divided + 1):
                t = i / n_divided
                divided_pos = np.zeros(DIMENSION_7D)
                divided_pos[:DIMENSION_3D] = pos1[:DIMENSION_3D] + t * (pos2[:DIMENSION_3D] - pos1[:DIMENSION_3D])
                divided_pos[DIMENSION_3D:] = self._rot.slerp(pos1[DIMENSION_3D:], pos2[DIMENSION_3D:], t)
                if self._interference_pos(divided_pos):
                    is_interference = True
                    break
        else:
            difference = pos2 - pos1
            distance = np.linalg.norm(difference)
            divided_dist = self._DIVIDED_DISTANCE_JOINT

            # 2点間を細かく分割し，各点で干渉していないかを確認する
            n_divided = max(int(distance / divided_dist), 1)
            for i in range(n_divided + 1):
                direct_pos  = i / n_divided * difference
                divided_pos = pos1 + direct_pos
                if self._interference_pos(divided_pos):
                    is_interference = True
                    break

        return is_interference

    def _interference_pos(self, pos: np.ndarray) -> bool:
        """
        干渉判定

        パラメータ
            pos: 位置/関節

        戻り値
            is_interference: True / False = 干渉あり / 干渉なし
        """
        is_interference = False

        if self._interpolation == INTERPOLATION.POSITION:
            try:
                # ノード(位置3 + クォータニオン4)を逆運動学用のpose(位置3 + オイラー角3)へ変換してから解く
                pose = self._pos_to_euler_pose(pos)
                thetas = self._robot.inverse_kinematics(pose)
                self._robot.update(thetas)
                if self._environment.is_collision_dist(self._robot.manager, margin=self._INTERFERENCE_MARGIN):
                    is_interference = True

            except Exception as e:
                is_interference = True

        else:
            self._robot.update(pos)
            if self._environment.is_collision_dist(self._robot.manager, margin=self._INTERFERENCE_MARGIN):
                is_interference = True

        return is_interference

    def _chk_end_pos_dist(self, pos: np.ndarray, end_pos: np.ndarray) -> bool:
        """
        終点との距離が一定範囲内であるかの確認

        パラメータ
            pos: ノード位置
            end_pos: 経路生成の終点

        戻り値
            is_near: True / False = 一定範囲内である / でない
        """
        is_near = False
        if self._interpolation == INTERPOLATION.POSITION:
            # 位置距離＋姿勢角度を合成したSE(3)距離でゴール判定する
            dist = self._se3_distance(pos, end_pos)
        else:
            dist = np.linalg.norm(end_pos - pos)

        if dist <= self._moving_value:
            if not self._line_interference(pos, end_pos):
                is_near = True

        return is_near

    def _fin_planning(self, start_pos: np.ndarray, end_pos: np.ndarray) -> None:
        """
        経路生成の終了処理（終点から親ノードを辿って経路を復元する）

        パラメータ
            start_pos: 経路生成の始点
            end_pos: 経路生成の終点
        """
        reverse_path = end_pos.reshape(1, -1)
        near_node = -1

        while True:
            node = self._start_tree.nodes[near_node]
            pos  = node[:self._NODE_NEAR_NODE_IDX].reshape(1, -1)
            near_node = int(node[self._NODE_NEAR_NODE_IDX])
            reverse_path = np.append(reverse_path, pos, axis=0)
            if near_node == INITIAL_NODE_NEAR_NODE:
                break

        # 終点から辿ったので，順番を反転して始点→終点の経路にする
        self._pathes = reverse_path[::-1]
        self._add_node_start_tree(end_pos, end_pos, self._start_tree.nodes.shape[0] - 1)

    def _calc_new_pos(self, random_pos: np.ndarray, near_node_pos: np.ndarray) -> np.ndarray:
        """
        最短ノードからランダムな値方向へ新しいノード(位置)を作成

        パラメータ
            random_pos: ランダムな位置
            near_node_pos: 最短ノード位置

        戻り値
            new_pos: 新しいノード
        """
        if self._interpolation == INTERPOLATION.POSITION:
            # SE(3)距離で測った全体距離に対し，moving_valueぶんだけ目標方向へ進める割合tを求める
            distance = self._se3_distance(near_node_pos, random_pos)
            if distance <= self._moving_value:
                # 目標が十分近ければそのまま採用する
                return random_pos.copy()

            t = self._moving_value / distance
            new_pos = np.zeros(DIMENSION_7D)
            # 位置は直線，姿勢はSLERP（球面線形補間）で割合tだけ進める
            new_pos[:DIMENSION_3D] = near_node_pos[:DIMENSION_3D] + t * (random_pos[:DIMENSION_3D] - near_node_pos[:DIMENSION_3D])
            new_pos[DIMENSION_3D:] = self._rot.slerp(near_node_pos[DIMENSION_3D:], random_pos[DIMENSION_3D:], t)
            return new_pos

        direction = random_pos - near_node_pos
        norm_direction = direction / (np.linalg.norm(direction) + EPSILON)
        new_pos = near_node_pos + norm_direction * self._moving_value

        return new_pos

    def _strict_planning_pos(self, start_pos: np.ndarray, end_pos: np.ndarray) -> None:
        """
        探索範囲を制限する

        パラメータ
            start_pos: 始点
            end_pos: 終点
        """
        if self._interpolation == INTERPOLATION.POSITION:
            # 姿勢はSO(3)上で一様サンプリングするため範囲制限せず，位置3次元だけ箱状に制限する
            all_pos = np.array([start_pos[:DIMENSION_3D], end_pos[:DIMENSION_3D]])
            min_pos = np.min(all_pos, axis=0)
            max_pos = np.max(all_pos, axis=0)
            strict_planning_pos = self._STRICT_PLANNING_ROB_POS
            self._strict_min_pos = min_pos - strict_planning_pos
            self._strict_max_pos = max_pos + strict_planning_pos
        else:
            all_pos = np.array([start_pos, end_pos])
            min_pos = np.min(all_pos, axis=0)
            max_pos = np.max(all_pos, axis=0)
            strict_planning_pos = self._STRICT_PLANNING_ROB_JOINT
            self._strict_min_pos = min_pos - strict_planning_pos
            self._strict_max_pos = max_pos + strict_planning_pos

    def _get_random_pos(self, target_pos: np.ndarray) -> np.ndarray:
        """
        ランダムな位置を取得（一定確率で終点そのものを選ぶ）

        パラメータ
            target_pos: 目標点

        戻り値
            random_pos: ランダムな位置
        """
        select_goal = np.random.rand()
        if select_goal < self._GOAL_SAMPLE_RATE:
            random_pos = target_pos
        elif self._interpolation == INTERPOLATION.POSITION:
            # 位置は箱状に一様，姿勢はSO(3)上で一様なクォータニオンを生成して結合する
            random_position   = np.random.uniform(self._strict_min_pos, self._strict_max_pos)
            random_quaternion = self._random_quaternion()
            random_pos = np.concatenate([random_position, random_quaternion])
        else:
            random_pos = np.random.uniform(self._strict_min_pos, self._strict_max_pos)

        return random_pos

    def _save(self) -> None:
        """
        生成した経路をファイル保存
        """
        if self._debug:
            np.savetxt(self._FILE_NAME_PATHES,            self._pathes)
            np.savetxt(self._FILE_NAME_START_TREE,        self._start_tree.nodes)
            np.savetxt(self._FILE_NAME_START_RANDOM_TREE, self._start_random_tree.nodes)
