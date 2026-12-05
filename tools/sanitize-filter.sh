#!/usr/bin/env bash
# clean 过滤器：提交时脱敏服务器与本机信息（云端副本），本地工作区文件保持原样
# 端口仅匹配 " -p <SERVER_PORT>"（ssh 参数形式），避免误伤数据集中 apigen:13690 等工具 ID
# 用法：既支持管道（git 调用方式）也支持文件参数（测试用）
exec sed -e 's/10\.68\.1\.87/<SERVER_HOST>/g' \
         -e 's/ -p <SERVER_PORT>/ -p <SERVER_PORT>/g' \
         -e 's/<SERVER_USER>/<SERVER_USER>/g' \
         -e 's|C:/Users/<USER>|C:/Users/<USER>|g' \
         -e 's|C:[\\/]Users[\\/]ADMIN|C:/Users/<USER>|g' \
         -e 's|/c/Users/<USER>|/c/Users/<USER>|g' \
         -e 's/gh[posur]_[A-Za-z0-9_]\{30,\}/<REDACTED_TOKEN>/g' \
         -e 's/github_pat_[A-Za-z0-9_]\{20,\}/<REDACTED_TOKEN>/g' \
         "$@"
