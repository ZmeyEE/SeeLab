"""Plugin system: feature packs (pip), model files, sample assets, custom modules.

    catalog.py     list of downloadable items (name, size, official source, install method); the single source of truth
    installer.py   downloader (resumable), pip installer, uninstaller, and detection of what is installed
    modules.py     custom modules: .py nodes the user puts in a folder, and flow fragments saved as modules

This package does not depend on Qt (the UI is in ui/plugin_center.py), so it can be tested alone and used by tools/fetch_models.py.
"""
