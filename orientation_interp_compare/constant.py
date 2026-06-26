# 複数ファイルで使用する定数の定義
from enum import Enum


# 次元数を定義
DIMENSION_NONE  = -1    # 未定義
DIMENSION_2D    =  2    # 2次元
DIMENSION_3D    =  3    # 3次元
DIMENSION_6D    =  6    # 6次元
DIMENSION_7D    =  7    # 7次元（位置3 + クォータニオン4。直交空間RRTのノード表現に使う）

# 単位クォータニオン(quaternion：回転を4つの数(w, x, y, z)で表す方法。四元数とも呼ぶ)の要素数
DIMENSION_QUATERNION = 4

# 回転軸（どの軸まわりに回すかを文字列で表す）
ROTATION_X_AXIS = "rot_x"   # x軸周りに回転
ROTATION_Y_AXIS = "rot_y"   # y軸周りに回転
ROTATION_Z_AXIS = "rot_z"   # z軸周りに回転
ROTATION_X_NEGATIVE_AXIS = "rot_neg_x"  # x軸周りに逆回転
ROTATION_Y_NEGATIVE_AXIS = "rot_neg_y"  # y軸周りに逆回転
ROTATION_Z_NEGATIVE_AXIS = "rot_neg_z"  # z軸周りに逆回転

# 0割を防ぐための微小な定数（分母が0に近いときの保険）
EPSILON = 1e-6

# RRT（Rapidly-exploring Random Trees：ランダムにツリーを広げて経路を探索するアルゴリズム）で使用する定数
# ノードの末尾に親ノード番号を格納するため，その要素番号を定義
RRT_NEAR_NODE_IDX      = -1
# 始点ノードの親ノード番号 (始点には親ノードが存在しない)
INITIAL_NODE_NEAR_NODE = -1


# 干渉物の名称を定義（描画やアニメーションで形状を見分けるのに使う）
class INTERFERENCE(Enum):
    """
    干渉物の名称を定義
    """
    NONE         = ""          # 未定義
    CIRCLE       = "circle"    # 円形の干渉物
    RECTANGLE    = "rectangle" # 長方形の干渉物
    BALL         = "ball"      # 球の干渉物
    CUBOID       = "cuboid"    # 直方体の干渉物


# 補間方法の定義（経路を関節空間でつなぐか，手先の位置空間でつなぐか）
class INTERPOLATION(Enum):
    """
    補間方法の定義
    """
    JOINT    = 10   # 関節空間での補間
    POSITION = 11   # 位置空間での補間
