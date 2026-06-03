# Git & GitHub 操作手册

> 个人查阅文档，基于实际使用场景整理。

---

## 目录

1. [核心概念](#1-核心概念)
2. [配置](#2-配置)
3. [仓库初始化与克隆](#3-仓库初始化与克隆)
4. [日常工作流：修改、提交](#4-日常工作流修改提交)
5. [远程仓库管理](#5-远程仓库管理)
6. [分支管理](#6-分支管理)
7. [推送与拉取](#7-推送与拉取)
8. [查看差异与历史](#8-查看差异与历史)
9. [.gitignore](#9-gitignore)
10. [撤销与修正](#10-撤销与修正)
11. [处理大文件](#11-处理大文件)
12. [常见场景速查](#12-常见场景速查)

---

## 1. 核心概念

### 三个区域

```
工作目录 (Working Directory)
    │  git add
    ▼
暂存区 (Staging Area / Index)
    │  git commit
    ▼
本地仓库 (Local Repository)
    │  git push
    ▼
远程仓库 (Remote Repository，如 GitHub)
```

### `git status` 对比的是什么？

`git status` **与网络无关**，只对比本地的两件事：

- **工作目录 vs 暂存区**：显示哪些文件被修改但未 `git add`
- **当前分支 vs 上游追踪分支的本地缓存**：显示 ahead/behind 几个 commit

> 上游追踪分支的本地缓存存储在 `.git/refs/remotes/` 中，不会自动联网刷新，需要 `git fetch` 更新。

### 远程（Remote）与上游（Upstream）

- **Remote**：远程仓库的别名，如 `origin`、`myfork`，本质是一个 URL 的别名。
- **上游（upstream tracking branch）**：本地分支绑定的远程分支，决定 `git push`/`git pull` 的默认目标。

```bash
git branch -vv          # 查看每个分支绑定的上游
```

---

## 2. 配置

### 三层优先级（高 → 低）

| 级别 | 文件位置 | 作用范围 |
|---|---|---|
| 仓库级 | `.git/config` | 仅当前项目 |
| 用户级 | `~/.gitconfig` | 当前系统用户 |
| 系统级 | `/etc/gitconfig` | 所有用户 |

### 常用配置命令

```bash
# 设置用户名和邮箱（推荐全局设置）
git config --global user.name "你的名字"
git config --global user.email "your@email.com"

# 只设置当前仓库
git config user.name "你的名字"
git config user.email "your@email.com"

# 查看所有配置及来源
git config --list --show-origin

# 查看当前仓库配置文件
cat .git/config
```

### `.git/config` 示例

```ini
[remote "origin"]
    url = https://github.com/原作者/repo.git
    fetch = +refs/heads/*:refs/remotes/origin/*

[remote "myfork"]
    url = https://github.com/你的用户名/repo.git
    fetch = +refs/heads/*:refs/remotes/myfork/*

[branch "main"]
    remote = origin          # 默认 push/pull 目标
    merge = refs/heads/main
```

---

## 3. 仓库初始化与克隆

```bash
# 在当前目录初始化新仓库
git init

# 克隆远程仓库（自动创建 origin）
git clone https://github.com/用户名/仓库名.git

# 克隆到指定目录
git clone https://github.com/用户名/仓库名.git 目标目录名

# 克隆指定分支
git clone -b 分支名 https://github.com/用户名/仓库名.git
```

---

## 4. 日常工作流：修改、提交

```bash
# 查看当前状态
git status

# 将文件加入暂存区
git add 文件名
git add .                   # 暂存所有修改（慎用，先检查 .gitignore）
git add -p                  # 交互式选择部分修改

# 提交
git commit -m "提交说明"

# 提交所有已追踪文件的修改（跳过 git add，但不包括新文件）
git commit -am "提交说明"

# 修正上一个 commit（未推送前）
git commit --amend --no-edit          # 不改 commit message
git commit --amend -m "新的说明"      # 修改 commit message
```

---

## 5. 远程仓库管理

```bash
# 查看所有远程
git remote -v

# 添加远程
git remote add myfork https://github.com/你的用户名/仓库名.git

# 修改远程 URL
git remote set-url origin https://新地址.git

# 删除远程
git remote remove myfork

# 重命名远程
git remote rename myfork upstream
```

### 典型多远程场景（Fork 工作流）

```
origin   → 原作者仓库（只读，用于同步上游更新）
myfork   → 你自己的仓库（可写，用于推送你的修改）
```

---

## 6. 分支管理

```bash
# 查看本地分支
git branch

# 查看所有分支（含远程）
git branch -a

# 查看分支及其上游绑定
git branch -vv

# 创建新分支
git branch 新分支名

# 切换分支
git checkout 分支名
git switch 分支名              # 新语法（推荐）

# 创建并切换
git checkout -b 新分支名
git switch -c 新分支名         # 新语法（推荐）

# 从指定远程分支创建本地分支
git checkout -b 本地分支名 origin/远程分支名

# 删除本地分支
git branch -d 分支名           # 安全删除（已合并才允许）
git branch -D 分支名           # 强制删除

# 删除远程分支
git push origin --delete 分支名

# 重命名当前分支
git branch -m 新分支名
```

### 合并分支

```bash
# 将其他分支合并到当前分支
git merge 其他分支名

# 变基（使历史更线性）
git rebase main
```

---

## 7. 推送与拉取

### 推送

```bash
# 推送到默认上游
git push

# 推送到指定远程的指定分支
git push myfork main

# 首次推送并设置上游（之后直接 git push 即可）
git push --set-upstream myfork main
git push -u myfork main        # 简写

# 强制推送（修正已推送的 commit 后使用，慎用！）
git push --force-with-lease    # 比 --force 更安全
```

### 拉取

```bash
# 拉取并自动合并（= fetch + merge）
git pull

# 拉取指定远程分支
git pull origin main

# 拉取并变基（历史更整洁）
git pull --rebase

# 只下载，不合并（推荐先 fetch 再手动决策）
git fetch origin
git fetch --all                # 拉取所有远程的更新
```

### 默认 push/pull 的判断逻辑

```
git push / git pull
    → 查找当前分支绑定的上游（git branch -vv 可查看）
    → 若无绑定，报错提示需要指定
```

---

## 8. 查看差异与历史

### 查看差异

```bash
# 工作目录 vs 暂存区（未 add 的改动）
git diff

# 暂存区 vs 最新 commit（已 add 但未 commit 的改动）
git diff --staged
git diff --cached              # 同上

# 当前分支 vs 指定分支
git diff origin/main

# 只看哪些文件有差异（不看具体内容）
git diff origin/main --name-only

# 两个分支之间的差异
git diff 分支A 分支B
```

### 查看与官方的差异（Fork 场景）

```bash
# 先拉取官方最新状态
git fetch origin

# 你比官方多了哪些 commit（你新增的）
git log origin/main..main --oneline

# 官方比你多了哪些 commit（你需要同步的）
git log main..origin/main --oneline

# 具体文件内容差异
git diff origin/main

# 同步官方更新到你的分支
git merge origin/main
# 或
git rebase origin/main
```

### 查看历史

```bash
# 简洁日志
git log --oneline

# 带图形的分支历史
git log --oneline --graph --all

# 查看某个文件的修改历史
git log --oneline -- 文件名

# 查看某次 commit 的具体改动
git show commit哈希值
```

---

## 9. .gitignore

`.gitignore` 告诉 git **永远不追踪**哪些文件。

```gitignore
# 忽略特定文件
vlm_s1_predictor/f_targets.npz

# 忽略某类后缀
*.pyc
*.pth
*.npz

# 忽略整个目录
__pycache__/
outputs/
pretrained_models/
.env

# 忽略但保留某个例外（用 ! 前缀）
*.log
!important.log
```

**重要规则：**

- 只对**尚未被追踪**的文件生效
- 如果文件已被 git 追踪，需要先 `git rm --cached 文件名` 停止追踪，再加入 `.gitignore`
- `.gitignore` 文件本身应该被提交到仓库

```bash
# 停止追踪某文件（保留本地文件）
git rm --cached 文件名
git rm --cached -r 目录名      # 递归

# 检查某文件为什么被忽略
git check-ignore -v 文件名
```

---

## 10. 撤销与修正

### 撤销工作目录的修改（未 add）

```bash
git checkout -- 文件名        # 旧语法
git restore 文件名             # 新语法（推荐）
```

### 撤销暂存区（已 add，未 commit）

```bash
git reset HEAD 文件名         # 旧语法
git restore --staged 文件名   # 新语法（推荐）
```

### 撤销 commit（未推送）

```bash
# 撤销最近一个 commit，保留改动在暂存区
git reset --soft HEAD~1

# 撤销最近一个 commit，保留改动在工作目录
git reset HEAD~1

# 撤销最近一个 commit，丢弃所有改动（危险！）
git reset --hard HEAD~1
```

### 撤销已推送的 commit（安全方式）

```bash
# 创建一个新 commit 来反转指定 commit（不破坏历史）
git revert commit哈希值
git push
```

### 从 commit 历史中彻底删除大文件

```bash
# 使用 git filter-repo（需安装：pip install git-filter-repo）
git filter-repo --path 大文件路径 --invert-paths

# 之后强制推送
git push --force-with-lease myfork main
```

---

## 11. 处理大文件

GitHub 单文件限制为 **100MB**，超过会拒绝推送。

### 方案一：从提交中移除（推荐）

```bash
# 检查哪些文件超过 50MB
find . -size +50M -not -path "./.git/*"

# 从追踪中移除（保留本地文件）
git rm --cached 大文件路径

# 加入 .gitignore
echo "大文件路径" >> .gitignore

# 修正上一个 commit
git add .gitignore
git commit --amend --no-edit

git push myfork main
```

### 方案二：使用 Git LFS（大文件版本管理）

```bash
# 安装 git-lfs
git lfs install

# 追踪指定类型的大文件
git lfs track "*.pth"
git lfs track "*.npz"

# 提交 .gitattributes
git add .gitattributes
git commit -m "Track large files with LFS"

git push myfork main
```

---

## 12. 常见场景速查

### 场景：从官方仓库 Fork 后，推送到自己的仓库

```bash
# 克隆官方仓库
git clone https://github.com/官方/repo.git
cd repo

# 添加自己的远程
git remote add myfork https://github.com/你/repo.git

# 做修改、提交
git add .
git commit -m "我的修改"

# 推送到自己的仓库
git push -u myfork main
```

### 场景：同步官方仓库的最新更新

```bash
git fetch origin
git merge origin/main        # 或 git rebase origin/main
git push myfork main         # 同步到自己的远程仓库
```

### 场景：在新功能分支上开发，完成后合并

```bash
# 创建功能分支
git switch -c feature/my-feature

# 开发、提交...
git add .
git commit -m "实现新功能"

# 推送功能分支
git push -u myfork feature/my-feature

# 合并回 main
git switch main
git merge feature/my-feature

# 删除功能分支
git branch -d feature/my-feature
git push myfork --delete feature/my-feature
```

### 场景：误提交了大文件，push 被拒绝

```bash
git rm --cached 大文件路径
echo "大文件路径" >> .gitignore
git add .gitignore
git commit --amend --no-edit
git push myfork main
```

### 场景：查看我相对于官方改了哪些内容

```bash
git fetch origin
git diff origin/main --name-only    # 文件列表
git diff origin/main                # 具体内容
git log origin/main..main --oneline # 我新增的 commit
```

---

## GitHub 认证说明

GitHub 已于 2021 年停止支持密码认证，现需使用 **Personal Access Token (PAT)**。

1. 访问 [GitHub Settings → Developer settings → Personal access tokens](https://github.com/settings/tokens)
2. 生成 Token，勾选 `repo` 权限
3. `git push` 时：
   - 用户名：填你的 GitHub 用户名
   - 密码：粘贴 Token（不是账户密码）

### 避免每次都输入密码

```bash
# 缓存凭证（临时，15分钟）
git config --global credential.helper cache

# 永久保存（明文存储，注意安全）
git config --global credential.helper store

# macOS 使用系统钥匙串
git config --global credential.helper osxkeychain
```
