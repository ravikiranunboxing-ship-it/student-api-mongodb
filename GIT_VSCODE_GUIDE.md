# Git with VSCode - Complete Guide

This guide demonstrates how to use Git version control with Visual Studio Code.

## 1. Initializing Git Repository

### From VSCode Terminal:
```bash
# Navigate to your project directory
cd "/Users/ravikiranreddybada/Documents/test clg"

# Initialize a new Git repository
git init

# Check the status
git status
```

### From VSCode GUI:
- Open the Source Control panel (Ctrl+Shift+G / Cmd+Shift+G)
- Click "Initialize Repository"

## 2. Basic Git Operations in VSCode

### Stage Changes:
1. Open Source Control panel (Ctrl+Shift+G)
2. Click the "+" button next to files to stage them
3. Or click "Stage All Changes" button

### Commit Changes:
1. Enter commit message in the text box
2. Click the checkmark button or press Cmd+Enter

### View Changes:
- Open Git panel to see all changes
- Click on a file to see diff view
- Green = Added, Red = Removed

## 3. Common Git Commands

### Check Status:
```bash
git status
```

### View History:
```bash
git log --oneline --graph --all
```

### Create & Switch Branches:
```bash
# Create new branch
git checkout -b feature-branch

# Switch branches
git checkout main
```

### Merge Branches:
```bash
# Merge feature branch into main
git checkout main
git merge feature-branch
```

## 4. VSCode Git Panel Features

### Source Control Panel:
- Shows changed files
- Stage/unstage files
- Commit changes
- Push/Pull from remote

### Git Timeline:
- View file history
- See previous versions
- Compare changes

### GitLens Extension (Recommended):
- Enhanced Git integration
- Inline blame annotations
- Repository exploration
- Comparison views

## 5. Working with Remote Repository

### Add Remote:
```bash
git remote add origin https://github.com/username/repo.git
```

### Push to Remote:
```bash
git push -u origin main
```

### Pull from Remote:
```bash
git pull origin main
```

### Clone Repository:
```bash
git clone https://github.com/username/repo.git
```

## 6. Practice Exercise

Try these commands in your project:

```bash
# 1. Check current status
git status

# 2. Create a new branch for your work
git checkout -b vscode-demo

# 3. Make some changes to a file, then stage and commit
git add git.py
git commit -m "Add Git with VSCode guide"

# 4. Switch back to main
git checkout main

# 5. View the branches
git branch -a
```

## 7. VSCode Settings for Git

Recommended VSCode settings for Git:

```json
{
  "git.enableSmartCommit": true,
  "git.autofetch": true,
  "git.confirmSync": false,
  "git.enableCommitSigning": false
}
```

## 8. Useful VSCode Git Shortcuts

| Action | Mac Shortcut | Windows Shortcut |
|--------|-------------|------------------|
| Open Source Control | Cmd+Shift+G | Ctrl+Shift+G |
| Stage File | Cmd+Shift+G then S | Ctrl+Shift+G then S |
| Commit | Cmd+Enter | Ctrl+Enter |
| Push | Cmd+Shift+P -> Git Push | Ctrl+Shift+P -> Git Push |
| Pull | Cmd+Shift+P -> Git Pull | Ctrl+Shift+P -> Git Pull |

## Summary

VSCode provides excellent Git integration:
1. **Visual diff viewer** - See changes graphically
2. **Source Control panel** - Stage, commit, and manage changes
3. **Built-in terminal** - Run any Git command
4. **GitLens extension** - Enhanced Git features

Start by initializing a repository with `git init` and explore the Source Control panel!

