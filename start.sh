#!/bin/bash

# 1. 环境激活逻辑
CONDA_PATH=$(conda info --base)/etc/profile.d/conda.sh
if [ -f "$CONDA_PATH" ]; then
    source "$CONDA_PATH"
fi

ENV_LIST=$(conda env list | awk '{print $1}' | grep -v '^#')

if echo "$ENV_LIST" | grep -qx "isaacsim5.1"; then
    echo "检测到 isaacsim5.1..."
    conda activate isaacsim5.1
elif echo "$ENV_LIST" | grep -qx "env_isaaclab"; then
    echo "未发现 isaacsim5.1，检测到 env_isaaclab，正在激活..."
    conda activate env_isaaclab
else
    echo "错误: 未找到所需环境。"
    exit 1
fi

CURRENT_ENV=$CONDA_DEFAULT_ENV
echo "当前环境: $CURRENT_ENV"

# 2. 参数解析与默认值处理函数
MODE=$1
EXTRA_ARGS="${@:2}"

function add_default_arg() {
    local key=$1
    local value=$2
    # 检查用户输入的参数中是否已经包含了该 key
    if [[ ! "$EXTRA_ARGS" =~ "$key" ]]; then
        echo "$key $value"
    fi
}

# 3. 配置不同模式的默认参数
FINAL_ARGS=""
if [ "$MODE" == "train" ]; then
    FINAL_ARGS+="$(add_default_arg "--task" "WL-Velocity-Flat-v0") "
    FINAL_ARGS+="$(add_default_arg "--num_envs" "4096") "
    FINAL_ARGS+="$(add_default_arg "--max_iterations" "20000") "
    FINAL_ARGS+="$(add_default_arg "--headless" "") "
elif [ "$MODE" == "play" ]; then
    FINAL_ARGS+="$(add_default_arg "--task" "WL-Velocity-Flat") "
    FINAL_ARGS+="$(add_default_arg "--num_envs" "32") "
else
    echo "用法: ./start.sh [train|play] [其他参数]"
    exit 1
fi

# 4. 根据环境动态确定脚本文件名
# 如果是 env_isaaclab 走标准版，如果是 isaacsim5.1 走 5.1 版
if [ "$CURRENT_ENV" == "env_isaaclab" ]; then
    PY_SCRIPT="scripts/rsl_rl/${MODE}.py"
elif [ "$CURRENT_ENV" == "isaacsim5.1" ]; then
    PY_SCRIPT="scripts/rsl_rl/${MODE}_5.1.py"
else
    echo "错误: 环境 $CURRENT_ENV 无法匹配脚本路径。"
    exit 1
fi

# 5. 执行最终命令
# 我们将模式参数 (train/play) 放在 python 脚本后面，随后跟上参数
FINAL_CMD="python $PY_SCRIPT $FINAL_ARGS $EXTRA_ARGS"

echo "------------------------------------------------"
echo "准备执行: $FINAL_CMD"
echo "------------------------------------------------"

eval $FINAL_CMD