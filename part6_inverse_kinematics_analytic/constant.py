# 複数ファイルで使用する定数の定義


# 次元数を定義
DIMENSION_NONE  = -1    # 未定義
DIMENSION_2D    =  2    # 2次元
DIMENSION_3D    =  3    # 3次元
DIMENSION_6D    =  6    # 6次元

# 回転軸（どの軸まわりに回すかを文字列で表す）
ROTATION_X_AXIS = "rot_x"   # x軸周りに回転
ROTATION_Y_AXIS = "rot_y"   # y軸周りに回転
ROTATION_Z_AXIS = "rot_z"   # z軸周りに回転
ROTATION_X_NEGATIVE_AXIS = "rot_neg_x"  # x軸周りに逆回転
ROTATION_Y_NEGATIVE_AXIS = "rot_neg_y"  # y軸周りに逆回転
ROTATION_Z_NEGATIVE_AXIS = "rot_neg_z"  # z軸周りに逆回転

# 0割を防ぐための微小な定数（分母が0に近いときの保険）
EPSILON = 1e-6
