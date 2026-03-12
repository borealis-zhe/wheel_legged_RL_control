#!/bin/bash

SRC_DIR=$(pwd)
DEST_DIR="rail6000@192.168.5.41:~/zhe/wheel_legged_RL_control/"
# DEST_DIR="rail@192.168.5.6:~/zhe/RL_IK_solver/"

IGNORE_FILE="$SRC_DIR/.gitignore"

if [ ! -f "$IGNORE_FILE" ]; then
    echo "⚠️ 警告: 当前目录没有 .gitignore 文件，将不使用排除规则。"
    USE_IGNORE=""
else
    USE_IGNORE="--exclude-from=$IGNORE_FILE"
fi

echo "即将执行以下同步操作："
echo ""
echo "rsync -avz --progress $USE_IGNORE \"$SRC_DIR/\" \"$DEST_DIR\" "
echo ""
read -p "按回车确认执行同步..."

rsync -avz --progress $USE_IGNORE "$SRC_DIR/" "$DEST_DIR" 
