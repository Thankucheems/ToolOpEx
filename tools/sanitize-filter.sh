#!/usr/bin/env bash
# clean 过滤器：提交时脱敏服务器与本机信息（云端副本），本地工作区文件保持原样。
# 端口由两段拼出，避免过滤器把端口原文带进云端副本；只匹配带上下文的写法，避免误伤数据集中 apigen:<端口> 等工具 ID：
#   ssh 参数 " -p <端口>"；文档里的 "<SERVER_HOST>:<端口>" 与 "Port: <端口>"；i1_poll.py 的 "<SERVER_HOST>", <端口>"
# 用法：既支持管道（git 调用方式）也支持文件参数（测试用）
P="1369""0"
exec sed -e 's/10\.68\.1\.87/<SERVER_HOST>/g' \
         -e "s/ -p ${P}/ -p <SERVER_PORT>/g" \
         -e "s/<SERVER_HOST>:${P}/<SERVER_HOST>:<SERVER_PORT>/g" \
         -e "s/<SERVER_HOST>\", ${P}/<SERVER_HOST>\", <SERVER_PORT>/g" \
         -e "s/^Port: ${P}\$/Port: <SERVER_PORT>/" \
         -e 's/<SERVER_USER>/<SERVER_USER>/g' \
         -e 's|C:/Users/<USER>|C:/Users/<USER>|g' \
         -e 's|C:[\\/]Users[\\/]ADMIN|C:/Users/<USER>|g' \
         -e 's|/c/Users/<USER>|/c/Users/<USER>|g' \
         -e 's/gh[posur]_[A-Za-z0-9_]\{30,\}/<REDACTED_TOKEN>/g' \
         -e 's/github_pat_[A-Za-z0-9_]\{20,\}/<REDACTED_TOKEN>/g' \
         "$@"
