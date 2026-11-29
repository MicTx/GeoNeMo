#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Script to add headers to files based on their extensions and filenames.

Adapted from an internal NVIDIA project's scripts/add_headers.py.
GeoNeMo's changes, each marked "GeoNeMo:" below, are:
- `git_tracked: true` in the configuration examines only files Git tracks, falling back
  to every file when Git is unavailable.
- The header goes after a Dockerfile parser directive (`# syntax=`) and after Markdown
  front matter, both of which must stay first.
- A header added to an empty file is not followed by a blank line.

This script supports:
- Multiple header/extension mappings
- Filename-based mappings for files without extensions (e.g., Dockerfile, Makefile)
- Custom search paths
- Ignore patterns for files and directories
- Configuration via YAML or JSON files
- Dry-run mode for testing
- Flexible comment styles for different file types
- Advanced header conflict detection and resolution
- Jupyter notebook metadata licensing support (SPDX identifiers in notebook.metadata.license)

For Jupyter notebooks (.ipynb files), the script adds licensing information to the notebook's
metadata field rather than as comments. This follows the convention recommended for notebook
licensing where the license is specified as an SPDX identifier in the metadata section.

The script automatically detects SPDX-License-Identifier tags in headers and extracts
the appropriate license identifier for notebook metadata. Common licenses like MIT,
Apache-2.0, BSD-3-Clause, GPL, etc. are automatically recognized.
"""

import argparse
import copy
import fnmatch
import json
import re
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class ConflictAction(Enum):
    """Enum for header conflict resolution actions."""

    SKIP = "skip"  # Skip files with existing headers (default)
    PREPEND = "prepend"  # Add new header above existing one
    REPLACE = "replace"  # Replace existing header with new one
    WARN = "warn"  # Warn about conflicts but don't modify


class HeaderConflict:
    """Represents a detected header conflict in a file."""

    def __init__(self, file_path: Path, existing_header: str, start_line: int, end_line: int):
        self.file_path = file_path
        self.existing_header = existing_header
        self.start_line = start_line
        self.end_line = end_line

    def __str__(self):
        return f"Header conflict in {self.file_path} (lines {self.start_line}-{self.end_line})"


class FileHeaderManager:
    """Manages adding headers to files based on extension mappings."""

    def __init__(self, config: dict):
        """Initialize the header manager with configuration."""
        self.config = config
        self.headers = config.get("headers", {})
        self.comment_styles = config.get("comment_styles", {})
        self.extension_mappings = config.get("extension_mappings", {})
        self.filename_mappings = config.get("filename_mappings", {})
        self.search_paths = config.get("search_paths", ["."])
        self.ignore_patterns = config.get("ignore_patterns", [])
        self.ignore_directories = config.get("ignore_directories", [])
        self.backup = config.get("backup", False)
        self.dry_run = config.get("dry_run", False)
        # GeoNeMo: examine only the files Git tracks, not build output or local caches.
        self.git_tracked = config.get("git_tracked", False)

        # Header conflict resolution settings
        conflict_action = config.get("header_conflict_action", "skip")
        self.conflict_action = ConflictAction(conflict_action)
        self.conflict_patterns = config.get(
            "header_conflict_patterns", self._default_header_patterns()
        )

        # Statistics for conflicts
        self.conflicts_found = []
        self.files_no_mapping = []
        self.files_needing_headers = []

        # Validate configuration
        self._validate_config()

    def _default_header_patterns(self) -> list[str]:
        """Get default patterns for detecting existing headers."""
        return [
            r'^\s*(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')',  # Python docstrings
            r"^\s*/\*[\s\S]*?\*/",  # Block comments
            r"^\s*#(?!!)[^\n]*(?:\n\s*#(?!!)[^\n]*)*",  # Shell/hash comments (excluding shebangs)
            r"^\s*//[^\n]*(?:\n\s*//[^\n]*)*",  # C++ style comments
            r"^\s*<!--[\s\S]*?-->",  # HTML comments
        ]

    def _validate_config(self):
        """Validate the configuration."""
        if not self.headers:
            raise ValueError("No headers defined in configuration")

        if not self.extension_mappings:
            raise ValueError("No extension mappings defined in configuration")

        if not self.comment_styles:
            raise ValueError("No comment styles defined in configuration")

        # Check that all referenced headers and comment styles exist
        all_mappings = list(self.extension_mappings.values()) + list(
            self.filename_mappings.values()
        )
        for mapping_config in all_mappings:
            if not isinstance(mapping_config, dict):
                raise ValueError(
                    "Extension and filename mappings must be dictionaries with 'header' and 'comment_style' keys"
                )

            header_name = mapping_config.get("header")
            comment_style = mapping_config.get("comment_style")

            if not header_name:
                raise ValueError("Extension mapping missing 'header' key")
            if not comment_style:
                raise ValueError("Extension mapping missing 'comment_style' key")

            if header_name not in self.headers:
                raise ValueError(
                    f"Header '{header_name}' referenced in extension mappings but not defined"
                )

            if comment_style not in self.comment_styles:
                raise ValueError(
                    f"Comment style '{comment_style}' referenced in extension mappings but not defined"
                )

    def _is_notebook_file(self, file_path: Path) -> bool:
        """Check if the file is a Jupyter notebook."""
        return file_path.suffix.lower() == ".ipynb"

    def _load_notebook(self, file_path: Path) -> dict[str, Any] | None:
        """Load a Jupyter notebook and return its JSON structure."""
        try:
            with open(file_path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError, UnicodeDecodeError):
            return None

    def _save_notebook(self, file_path: Path, notebook: dict[str, Any]) -> bool:
        """Save a Jupyter notebook JSON structure to file."""
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(notebook, f, indent=2, ensure_ascii=False)
                f.write("\n")  # Add trailing newline
            return True
        except Exception:
            return False

    def _get_notebook_license_info(self, notebook: dict[str, Any]) -> str | None:
        """Extract license information from notebook metadata."""
        metadata = notebook.get("metadata", {})
        return metadata.get("license")

    def _parse_license_from_header(self, header_content: str) -> str | None:
        """Parse SPDX license identifier from header content."""
        # Look for SPDX-License-Identifier pattern
        spdx_pattern = r"SPDX-License-Identifier:\s*([^\s\n]+)"
        match = re.search(spdx_pattern, header_content)
        if match:
            return match.group(1)

        # Fallback: try to infer common licenses from content
        content_lower = header_content.lower()
        if "mit license" in content_lower or "mit" in content_lower:
            return "MIT"
        elif "apache license" in content_lower or "apache-2.0" in content_lower:
            return "Apache-2.0"
        elif "bsd" in content_lower:
            if "3-clause" in content_lower:
                return "BSD-3-Clause"
            elif "2-clause" in content_lower:
                return "BSD-2-Clause"
            else:
                return "BSD"
        elif "gpl" in content_lower:
            if "gpl-3" in content_lower or "version 3" in content_lower:
                return "GPL-3.0"
            elif "gpl-2" in content_lower or "version 2" in content_lower:
                return "GPL-2.0"
            else:
                return "GPL"
        elif "proprietary" in content_lower or "nvidia" in content_lower:
            return "PROPRIETARY"

        return None

    def _set_notebook_license_info(
        self, notebook: dict[str, Any], license_id: str
    ) -> dict[str, Any]:
        """Set license information in notebook metadata."""
        notebook_copy = copy.deepcopy(notebook)

        # Ensure metadata exists
        if "metadata" not in notebook_copy:
            notebook_copy["metadata"] = {}

        # Set the license
        notebook_copy["metadata"]["license"] = license_id

        return notebook_copy

    def _detect_notebook_license_conflict(
        self, file_path: Path, expected_license: str
    ) -> HeaderConflict | None:
        """Detect license conflicts in notebook metadata."""
        notebook = self._load_notebook(file_path)
        if not notebook:
            return None

        existing_license = self._get_notebook_license_info(notebook)
        if existing_license and existing_license != expected_license:
            return HeaderConflict(
                file_path=file_path,
                existing_header=f"License: {existing_license}",
                start_line=1,  # Metadata is conceptually at the beginning
                end_line=1,
            )

        return None

    def _format_header_with_comments(
        self, header_content: str, comment_style: dict, file_content: str = ""
    ) -> str:
        """Format header content with the specified comment style."""
        style_type = comment_style.get("type", "block")

        if style_type == "metadata":
            # Jupyter notebook metadata - extract license identifier
            license_id = self._parse_license_from_header(header_content)
            if not license_id:
                # Default to PROPRIETARY if we can't parse a license
                license_id = "PROPRIETARY"
            return license_id

        elif style_type == "docstring":
            # Python-style docstring
            wrapper = comment_style.get("wrapper", '"""')
            return f"{wrapper}\n{header_content.strip()}\n{wrapper}"

        elif style_type == "block":
            # C-style block comment
            prefix = comment_style.get("prefix", "/*")
            suffix = comment_style.get("suffix", " */")
            line_prefix = comment_style.get("line_prefix", " * ")

            lines = header_content.strip().split("\n")
            formatted_lines = [prefix]
            for line in lines:
                if line.strip():
                    formatted_lines.append(f"{line_prefix}{line}")
                else:
                    formatted_lines.append(line_prefix.rstrip())
            formatted_lines.append(suffix)
            return "\n".join(formatted_lines)

        elif style_type == "line":
            # Shell-style line comments
            line_prefix = comment_style.get("prefix", "#")
            shebang = comment_style.get("shebang", "")

            lines = header_content.strip().split("\n")
            formatted_lines = []

            # Only add shebang if file doesn't already have one
            if shebang and not file_content.startswith("#!"):
                formatted_lines.append(shebang)
                formatted_lines.append(f"{line_prefix}")

            for line in lines:
                if line.strip():
                    formatted_lines.append(f"{line_prefix} {line}")
                else:
                    formatted_lines.append(line_prefix)

            # Only add trailing comment line if we added a shebang
            if shebang and not file_content.startswith("#!"):
                formatted_lines.append(f"{line_prefix}")

            return "\n".join(formatted_lines)

        else:
            raise ValueError(f"Unknown comment style type: {style_type}")

    def _should_ignore_path(self, path: Path) -> bool:
        """Check if a path should be ignored based on ignore patterns."""
        path_str = str(path)

        # Check directory ignore patterns
        for part in path.parts:
            if part in self.ignore_directories:
                return True

        # Check file/path ignore patterns
        for pattern in self.ignore_patterns:
            if fnmatch.fnmatch(path_str, pattern) or fnmatch.fnmatch(path.name, pattern):
                return True

        return False

    def _get_header_for_file(self, file_path: Path) -> str | None:
        """Get the appropriate header for a file based on its filename or extension."""
        # First, try exact filename match (for files like Dockerfile, Makefile, etc.)
        filename = file_path.name
        if filename in self.filename_mappings:
            mapping_config = self.filename_mappings[filename]
        else:
            # Fall back to extension-based mapping
            extension = file_path.suffix.lower()

            # Try exact extension match
            mapping_config = None
            if extension in self.extension_mappings:
                mapping_config = self.extension_mappings[extension]
            else:
                # Try extension without dot
                extension_no_dot = extension.lstrip(".")
                if extension_no_dot in self.extension_mappings:
                    mapping_config = self.extension_mappings[extension_no_dot]

            if mapping_config is None:
                return None

        # Get header and comment style from configuration
        header_name = mapping_config.get("header")
        comment_style_name = mapping_config.get("comment_style")

        if not header_name or not comment_style_name:
            return None

        header_content = self.headers.get(header_name)
        comment_style = self.comment_styles.get(comment_style_name)

        if not header_content or not comment_style:
            return None

        # Read file content to check for existing shebang
        try:
            with open(file_path, encoding="utf-8", errors="ignore") as f:
                file_content = f.read()
        except Exception:
            file_content = ""

        return self._format_header_with_comments(header_content, comment_style, file_content)

    def _get_file_specific_conflict_patterns(self, file_path: Path) -> list[str]:
        """Get conflict patterns specific to the file's comment style."""
        # Get the mapping for this file
        filename = file_path.name
        if filename in self.filename_mappings:
            mapping_config = self.filename_mappings[filename]
        else:
            extension = file_path.suffix.lower()
            mapping_config = None
            if extension in self.extension_mappings:
                mapping_config = self.extension_mappings[extension]
            else:
                # Try extension without dot
                extension_no_dot = extension.lstrip(".")
                if extension_no_dot in self.extension_mappings:
                    mapping_config = self.extension_mappings[extension_no_dot]

        if not mapping_config:
            # No mapping found, return all patterns (fallback)
            return self.conflict_patterns

        comment_style_name = mapping_config.get("comment_style")
        if not comment_style_name:
            return self.conflict_patterns

        comment_style = self.comment_styles.get(comment_style_name)
        if not comment_style:
            return self.conflict_patterns

        # Build patterns based on comment style type
        style_type = comment_style.get("type", "block")
        patterns = []

        if style_type == "docstring":
            # Python-style docstring
            wrapper = comment_style.get("wrapper", '"""')
            if wrapper == '"""':
                patterns.append(r'^\s*"""[\s\S]*?"""')
            elif wrapper == "'''":
                patterns.append(r"^\s*'''[\s\S]*?'''")
            else:
                # Generic docstring pattern
                patterns.append(r'^\s*(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')')

        elif style_type == "block":
            # C-style block comment
            prefix = comment_style.get("prefix", "/*")
            suffix = comment_style.get("suffix", " */")
            if prefix == "/*" and suffix.endswith("*/"):
                patterns.append(r"^\s*/\*[\s\S]*?\*/")
            else:
                # Generic block comment pattern based on actual prefixes
                escaped_prefix = re.escape(prefix)
                escaped_suffix = re.escape(suffix.strip())
                patterns.append(f"^\\s*{escaped_prefix}[\\s\\S]*?{escaped_suffix}")

        elif style_type == "line":
            # Line comments (shell, etc.)
            line_prefix = comment_style.get("prefix", "#")
            if line_prefix == "#":
                # For hash comments, exclude shebangs
                patterns.append(r"^\s*#(?!!)[^\n]*(?:\n\s*#(?!!)[^\n]*)*")
            elif line_prefix == "//":
                # C++ style comments
                patterns.append(r"^\s*//[^\n]*(?:\n\s*//[^\n]*)*")
            else:
                # Generic line comment pattern
                escaped_prefix = re.escape(line_prefix)
                patterns.append(f"^\\s*{escaped_prefix}[^\\n]*(?:\\n\\s*{escaped_prefix}[^\\n]*)*")

        # If no patterns were generated, fall back to all patterns
        if not patterns:
            return self.conflict_patterns

        return patterns

    def _detect_existing_header(self, file_path: Path) -> HeaderConflict | None:
        """Detect existing headers in a file using file-type-specific pattern matching."""
        try:
            with open(file_path, encoding="utf-8", errors="ignore") as f:
                content = f.read()

            # Use the same logic as _get_header_insertion_point to find where headers should start
            search_start_pos, _ = self._get_header_insertion_point(content, file_path)

            # Search for headers after the proper insertion point (after shebang)
            search_content = content[search_start_pos:]

            # Get the expected header for this file to compare against
            expected_header = self._get_header_for_file(file_path)
            if expected_header:
                # Try to match the expected header pattern at the beginning of the search content
                if self._find_expected_header_match(search_content, expected_header):
                    # Extract the header content for comparison
                    header_text = self._extract_header_for_comparison(
                        search_content, expected_header
                    )
                    if header_text:
                        # Calculate actual line numbers
                        lines_before_search = content[:search_start_pos].count("\n")
                        start_line = lines_before_search + 1
                        end_line = start_line + header_text.count("\n")

                        return HeaderConflict(file_path, header_text.strip(), start_line, end_line)

            # Use file-specific patterns instead of generic ones
            file_patterns = self._get_file_specific_conflict_patterns(file_path)
            for pattern in file_patterns:
                match = re.match(pattern, search_content, re.MULTILINE | re.DOTALL | re.IGNORECASE)
                if match:
                    header_text = match.group(0)

                    # For hash-style comments, try to be smarter about detecting the end of the header
                    if pattern.startswith(r"^\s*#"):
                        header_text = self._extract_complete_hash_header(search_content)
                        if not header_text:
                            continue

                    # Calculate actual line numbers (accounting for content before search start)
                    lines_before_search = content[:search_start_pos].count("\n")
                    start_line = lines_before_search + 1
                    end_line = start_line + header_text.count("\n")

                    return HeaderConflict(file_path, header_text.strip(), start_line, end_line)

            return None

        except Exception:
            return None

    def _find_expected_header_match(self, content: str, expected_header: str) -> bool:
        """Check if the content starts with something that matches the expected header pattern."""
        # Normalize both content and expected header for comparison
        content_lines = content.split("\n")
        expected_lines = expected_header.split("\n")

        # Check if we have enough content lines to match the expected header
        if len(content_lines) < len(expected_lines):
            return False

        # Compare the first N lines where N is the length of expected header
        for i, expected_line in enumerate(expected_lines):
            if i >= len(content_lines):
                return False

            content_line = content_lines[i]

            # Normalize both lines by removing comment prefixes and comparing content
            content_norm = self._normalize_line(content_line)
            expected_norm = self._normalize_line(expected_line)

            if content_norm != expected_norm:
                return False

        return True

    def _extract_header_for_comparison(self, content: str, expected_header: str) -> str:
        """Extract exactly the number of lines needed to match the expected header."""
        content_lines = content.split("\n")
        expected_lines = expected_header.split("\n")

        # Extract the same number of lines as the expected header
        header_lines = content_lines[: len(expected_lines)]

        return "\n".join(header_lines)

    def _normalize_line(self, line: str) -> str:
        """Normalize a single line for comparison by removing comment prefixes."""
        line = line.strip()

        # Remove comment prefixes
        if line.startswith("#"):
            line = line[1:].strip()
        elif line.startswith("//") or line.startswith("* "):
            line = line[2:].strip()
        elif line.startswith("*"):
            line = line[1:].strip()

        return line.lower().strip()

    def _extract_complete_hash_header(self, content: str) -> str:
        """Extract a complete hash-commented header from content."""
        lines = content.split("\n")
        header_lines = []

        # Look for consecutive hash-commented lines that form a header
        for line in lines:
            stripped = line.strip()

            # If it's a hash comment or empty line
            if stripped.startswith("#") or stripped == "":
                header_lines.append(line)

                # Check if this looks like the end of a header block
                if stripped.startswith("#") and stripped.endswith("."):
                    # This might be the last line of a header (ends with period)
                    # Check if the next few lines are not header-like
                    continue
            else:
                # Non-hash comment line found, stop collecting header
                break

        # Post-process to remove trailing empty lines
        while header_lines and header_lines[-1].strip() == "":
            header_lines.pop()

        if header_lines:
            return "\n".join(header_lines)

        return ""

    def _is_same_header(self, existing_header: str, new_header: str) -> bool:
        """Check if an existing header is essentially the same as the new one."""

        def normalize_header(header_text):
            """Normalize header text by extracting just the content without comment formatting."""
            lines = header_text.strip().split("\n")
            content_lines = []

            for line in lines:
                # Remove leading/trailing whitespace
                line = line.strip()

                # Skip completely empty lines
                if not line:
                    continue

                # Remove comment prefixes and extract content
                content = ""
                if (
                    line.startswith('"""')
                    or line.startswith("'''")
                    or line.endswith('"""')
                    or line.endswith("'''")
                ):
                    # Skip docstring delimiters
                    continue
                elif line.startswith("/*") or line.startswith("*/"):
                    # Skip block comment start/end delimiters
                    continue
                elif line.startswith("* "):
                    # Remove block comment line prefix
                    content = line[2:].strip()
                elif line.startswith("*"):
                    # Remove block comment line prefix (no space)
                    content = line[1:].strip()
                elif line.startswith("#"):
                    # Remove hash comment prefix
                    content = line[1:].strip()
                elif line.startswith("//"):
                    # Remove C++ style comment prefix
                    content = line[2:].strip()
                else:
                    # No comment prefix detected, use line as-is
                    content = line.strip()

                # Only add non-empty content
                if content:
                    content_lines.append(content.lower().strip())

            return content_lines

        # Normalize both headers
        existing_content = normalize_header(existing_header)
        new_content = normalize_header(new_header)

        # Enhanced debug output
        debug_mode = False  # Can be set to False to disable
        if debug_mode and len(existing_content) > 0 and len(new_content) > 0:
            print(f"  [DEBUG] Normalized existing header ({len(existing_content)} lines):")
            for i, line in enumerate(existing_content):
                print(f"    {i}: '{line}'")
            print(f"  [DEBUG] Normalized new header ({len(new_content)} lines):")
            for i, line in enumerate(new_content):
                print(f"    {i}: '{line}'")

        if len(existing_content) == 0 or len(new_content) == 0:
            return False

        # Instead of requiring exact match, check if the new header content
        # is present at the beginning of the existing content
        # This allows for additional content after the expected header

        if len(existing_content) < len(new_content):
            if debug_mode:
                print(
                    f"  [DEBUG] Existing content too short: existing={len(existing_content)}, new={len(new_content)}"
                )
            return False

        # Compare the first N lines where N is the length of new header
        for i, new_line in enumerate(new_content):
            if i >= len(existing_content):
                if debug_mode:
                    print(f"  [DEBUG] Not enough existing content lines at position {i}")
                return False

            existing_line = existing_content[i]

            # Clean up common variations in spacing and punctuation
            existing_clean = " ".join(existing_line.split())
            new_clean = " ".join(new_line.split())

            if existing_clean != new_clean:
                if debug_mode:
                    print(f"  [DEBUG] Line {i} differs:")
                    print(f"    Existing: '{existing_clean}'")
                    print(f"    New:      '{new_clean}'")
                return False

        # If we got here, the new header content matches the beginning of existing content
        return True

    def _handle_header_conflict(
        self,
        file_path: Path,
        existing_conflict: HeaderConflict,
        new_header: str,
        dry_run: bool = False,
    ) -> tuple[bool, str]:
        """
        Handle a header conflict based on the configured action.

        Args:
            file_path: Path to the file
            existing_conflict: The detected header conflict
            new_header: The new header to add
            dry_run: If True, don't actually modify files

        Returns:
            Tuple of (success, action_taken)
        """
        if self.conflict_action == ConflictAction.SKIP:
            return False, "existing header detected, skipping"

        elif self.conflict_action == ConflictAction.WARN:
            print(f"  WARNING: {existing_conflict}")
            print(f"    Existing header: {existing_conflict.existing_header[:100]}...")
            return False, "warned about conflict, no action taken"

        elif self.conflict_action == ConflictAction.PREPEND:
            if dry_run:
                return True, "prepended new header above existing"
            else:
                return self._prepend_header(
                    file_path, new_header
                ), "prepended new header above existing"

        elif self.conflict_action == ConflictAction.REPLACE:
            if dry_run:
                return True, "replaced existing header"
            else:
                return self._replace_header(
                    file_path, existing_conflict, new_header
                ), "replaced existing header"

        return False, "unknown conflict action"

    def _prepend_header(self, file_path: Path, new_header: str) -> bool:
        """Prepend new header above existing content, but after any shebang."""
        try:
            with open(file_path, encoding="utf-8") as f:
                content = f.read()

            # Get correct insertion point (after shebang if present)
            insertion_pos, prefix_content = self._get_header_insertion_point(content, file_path)
            remaining_content = content[insertion_pos:]

            # Build new content with header inserted at correct position
            if prefix_content:
                # File has shebang: prefix + header + remaining content
                new_content = prefix_content + new_header.rstrip() + _separator(remaining_content) + remaining_content
            else:
                # No shebang: header + original content
                new_content = new_header.rstrip() + _separator(content) + content

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(new_content)

            return True
        except Exception:
            return False

    def _replace_header(
        self, file_path: Path, existing_conflict: HeaderConflict, new_header: str
    ) -> bool:
        """Replace existing header with new one."""
        try:
            with open(file_path, encoding="utf-8") as f:
                lines = f.readlines()

            # Remove the existing header lines
            # Note: line numbers are 1-indexed, but list is 0-indexed
            start_idx = existing_conflict.start_line - 1
            end_idx = existing_conflict.end_line

            # Keep content before header, add new header, keep content after
            before_header = lines[:start_idx]
            after_header = lines[end_idx:]

            # Combine with new header
            new_lines = before_header + [new_header.rstrip() + "\n\n"] + after_header

            with open(file_path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)

            return True
        except Exception:
            return False

    def _backup_file(self, file_path: Path):
        """Create a backup of the file."""
        if self.backup:
            backup_path = file_path.with_suffix(file_path.suffix + ".bak")
            shutil.copy2(file_path, backup_path)
            print(f"  Created backup: {backup_path}")

    def _add_header_to_file(self, file_path: Path, header: str) -> str:
        """Add header to a specific file. Returns status: 'processed', 'already_correct', 'skipped', 'error'."""
        try:
            # Special handling for Jupyter notebooks
            if self._is_notebook_file(file_path):
                return self._add_header_to_notebook(file_path, header)

            # Regular file processing (existing logic)
            # Check for existing headers
            existing_conflict = self._detect_existing_header(file_path)

            if existing_conflict:
                # Check if the existing header is the same as what we want to add
                is_same = self._is_same_header(existing_conflict.existing_header, header)

                if is_same:
                    if self.dry_run:
                        print(f"  [DRY RUN] File already has correct header: {file_path}")
                    else:
                        print(f"  File already has correct header: {file_path}")
                    return "already_correct"

                self.conflicts_found.append(existing_conflict)

                if self.dry_run:
                    print(f"  [DRY RUN] Conflict detected: {existing_conflict}")
                    success, action = self._handle_header_conflict(
                        file_path, existing_conflict, header, self.dry_run
                    )
                    print(f"  [DRY RUN] Would: {action}")
                    return "processed" if success else "skipped"
                else:
                    # Create backup before making changes
                    self._backup_file(file_path)

                    success, action = self._handle_header_conflict(
                        file_path, existing_conflict, header, self.dry_run
                    )
                    print(f"  {action.title()}: {file_path}")
                    return "processed" if success else "skipped"
            else:
                # No conflict, add header normally
                if self.dry_run:
                    print(f"  [DRY RUN] Would add header to: {file_path}")
                    return "processed"

                # Create backup if requested
                self._backup_file(file_path)

                # Read current content
                with open(file_path, encoding="utf-8") as f:
                    content = f.read()

                # Get correct insertion point (after shebang if present)
                insertion_pos, prefix_content = self._get_header_insertion_point(content, file_path)
                remaining_content = content[insertion_pos:]

                # Build new content with header inserted at correct position
                if prefix_content:
                    # File has shebang: prefix + header + remaining content
                    new_content = prefix_content + header.rstrip() + _separator(remaining_content) + remaining_content
                else:
                    # No shebang: header + original content
                    new_content = header.rstrip() + _separator(content) + content

                # Write back to file
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(new_content)

                print(f"  Added header to: {file_path}")
                return "processed"

        except Exception as e:
            print(f"  Error processing {file_path}: {e}")
            return "error"

    def _add_header_to_notebook(self, file_path: Path, license_id: str) -> str:
        """Add license information to a Jupyter notebook's metadata."""
        try:
            # Load the notebook
            notebook = self._load_notebook(file_path)
            if not notebook:
                print(f"  Error: Could not load notebook: {file_path}")
                return "error"

            # Check existing license
            existing_license = self._get_notebook_license_info(notebook)

            if existing_license:
                if existing_license == license_id:
                    if self.dry_run:
                        print(f"  [DRY RUN] Notebook already has correct license: {file_path}")
                    else:
                        print(f"  Notebook already has correct license: {file_path}")
                    return "already_correct"

                # License conflict detected
                conflict = HeaderConflict(
                    file_path=file_path,
                    existing_header=f"License: {existing_license}",
                    start_line=1,
                    end_line=1,
                )
                self.conflicts_found.append(conflict)

                if self.dry_run:
                    print(
                        f"  [DRY RUN] License conflict detected: existing='{existing_license}', new='{license_id}'"
                    )
                    success, action = self._handle_notebook_license_conflict(
                        file_path, existing_license, license_id, True
                    )
                    print(f"  [DRY RUN] Would: {action}")
                    return "processed" if success else "skipped"
                else:
                    # Create backup before making changes
                    self._backup_file(file_path)

                    success, action = self._handle_notebook_license_conflict(
                        file_path, existing_license, license_id, False
                    )
                    print(f"  {action.title()}: {file_path}")
                    return "processed" if success else "skipped"
            else:
                # No existing license, add new one
                if self.dry_run:
                    print(
                        f"  [DRY RUN] Would add license '{license_id}' to notebook metadata: {file_path}"
                    )
                    return "processed"

                # Create backup if requested
                self._backup_file(file_path)

                # Add license to metadata
                updated_notebook = self._set_notebook_license_info(notebook, license_id)

                # Save the updated notebook
                if self._save_notebook(file_path, updated_notebook):
                    print(f"  Added license '{license_id}' to notebook metadata: {file_path}")
                    return "processed"
                else:
                    print(f"  Error saving notebook: {file_path}")
                    return "error"

        except Exception as e:
            print(f"  Error processing notebook {file_path}: {e}")
            return "error"

    def _handle_notebook_license_conflict(
        self, file_path: Path, existing_license: str, new_license: str, dry_run: bool
    ) -> tuple[bool, str]:
        """Handle license conflicts in Jupyter notebooks."""
        if self.conflict_action == ConflictAction.SKIP:
            return False, f"existing license '{existing_license}' detected, skipping"

        elif self.conflict_action == ConflictAction.WARN:
            print(f"  WARNING: License conflict in {file_path}")
            print(f"    Existing license: {existing_license}")
            print(f"    New license: {new_license}")
            return False, "warned about license conflict, no action taken"

        elif self.conflict_action == ConflictAction.PREPEND:
            # For notebooks, prepend doesn't make sense, so treat as replace
            return self._handle_notebook_license_conflict_replace(file_path, new_license, dry_run)

        elif self.conflict_action == ConflictAction.REPLACE:
            return self._handle_notebook_license_conflict_replace(file_path, new_license, dry_run)

        return False, "unknown conflict action"

    def _handle_notebook_license_conflict_replace(
        self, file_path: Path, new_license: str, dry_run: bool
    ) -> tuple[bool, str]:
        """Replace existing license in notebook metadata."""
        if dry_run:
            return True, f"replaced license with '{new_license}'"

        try:
            notebook = self._load_notebook(file_path)
            if not notebook:
                return False, "could not load notebook"

            updated_notebook = self._set_notebook_license_info(notebook, new_license)

            if self._save_notebook(file_path, updated_notebook):
                return True, f"replaced license with '{new_license}'"
            else:
                return False, "failed to save notebook"
        except Exception:
            return False, "error updating notebook license"

    def _find_files(self) -> list[Path]:
        """Find all files to process based on search paths and ignore patterns."""
        files = []

        listed = None
        if self.git_tracked:
            # GeoNeMo: list tracked files, skipping symbolic links and deleted files. Without
            # Git, or outside a checkout, walk the search paths as below instead.
            try:
                listed = subprocess.run(
                    ["git", "ls-files", "-z", "--", *self.search_paths],
                    check=True,
                    capture_output=True,
                ).stdout
            except (OSError, subprocess.CalledProcessError):
                print("Warning: git ls-files is unavailable; examining every file instead")
        if listed is not None:
            for name in sorted(item.decode("utf-8") for item in listed.split(b"\0") if item):
                file_path = Path(name)
                if (
                    file_path.is_file()
                    and not file_path.is_symlink()
                    and not self._should_ignore_path(file_path)
                ):
                    files.append(file_path)
            return files

        for search_path in self.search_paths:
            path = Path(search_path)
            if not path.exists():
                print(f"Warning: Search path does not exist: {path}")
                continue

            if path.is_file():
                if not self._should_ignore_path(path):
                    files.append(path)
            else:
                # Recursively find files
                for file_path in path.rglob("*"):
                    if file_path.is_file() and not self._should_ignore_path(file_path):
                        files.append(file_path)

        return files

    def process_files(self) -> dict[str, int]:
        """Process all files and add headers where appropriate."""
        stats = {
            "processed": 0,
            "skipped": 0,
            "errors": 0,
            "no_header_mapping": 0,
            "already_correct": 0,
        }

        files = self._find_files()
        total_files = len(files)

        print(f"Found {total_files} files to examine")

        if self.dry_run:
            print("DRY RUN MODE - No files will be modified")

        print()

        for file_path in files:
            header = self._get_header_for_file(file_path)

            if header is None:
                stats["no_header_mapping"] += 1
                self.files_no_mapping.append(file_path)
                continue

            print(f"Processing: {file_path}")

            result = self._add_header_to_file(file_path, header)
            if result == "processed":
                stats["processed"] += 1
                self.files_needing_headers.append(file_path)
            elif result == "already_correct":
                stats["already_correct"] += 1
            elif result == "error":
                stats["errors"] += 1
            else:
                stats["skipped"] += 1

        return stats

    def print_summary(self, stats: dict[str, int]):
        """Print a summary of the processing results."""
        total_files = (
            stats["processed"]
            + stats["already_correct"]
            + stats["skipped"]
            + stats["no_header_mapping"]
            + stats["errors"]
        )

        print("\n" + "=" * 50)
        print("SUMMARY")
        print("=" * 50)
        print(f"Total files examined: {total_files}")
        print(f"Files processed (headers added): {stats['processed']}")
        print(f"Files already correct: {stats['already_correct']}")
        print(f"Files skipped: {stats['skipped']}")
        print(f"Files with no header mapping: {stats['no_header_mapping']}")
        print(f"Errors: {stats['errors']}")
        print(f"Header conflicts detected: {len(self.conflicts_found)}")

        if self.conflicts_found and self.conflict_action == ConflictAction.WARN:
            print(f"\nConflict resolution action: {self.conflict_action.value}")
            print("Files with header conflicts:")
            for conflict in self.conflicts_found:
                print(f"  - {conflict.file_path} (lines {conflict.start_line}-{conflict.end_line})")
        elif self.conflicts_found:
            print(f"Conflict resolution action: {self.conflict_action.value}")

        # List files that need headers (dry-run) or had headers added (process mode)
        if self.files_needing_headers:
            if self.dry_run:
                print("\nFiles that need headers:")
            else:
                print("\nFiles that had headers added:")
            for file_path in self.files_needing_headers:
                print(f"  - {file_path}")

        # List files with no header mapping
        if self.files_no_mapping:
            print("\nFiles with no header mapping:")
            for file_path in self.files_no_mapping:
                filename = file_path.name
                extension = file_path.suffix if file_path.suffix else "(no extension)"
                print(f"  - {file_path} [filename: {filename}, extension: {extension}]")

        if self.dry_run:
            print("\nThis was a dry run - no files were actually modified.")

    def _get_header_insertion_point(
        self, content: str, file_path: Path | None = None
    ) -> tuple[int, str]:
        """
        Get the correct insertion point for headers, accounting for shebangs.

        Returns:
            Tuple of (insertion_position, prefix_content)
            - insertion_position: character position where header should be inserted
            - prefix_content: content that should come before the header (e.g., shebang)
        """
        lines = content.split("\n")
        insertion_line_idx = 0

        # Handle shebang
        if content.startswith("#!"):
            insertion_line_idx = 1  # Start after shebang line

        if content.startswith("<?xml version="):
            insertion_line_idx = 1

        # GeoNeMo: a Dockerfile parser directive such as "# syntax=" must stay on line 1.
        if file_path is not None and _is_dockerfile(file_path) and DOCKER_DIRECTIVE.match(lines[0]):
            insertion_line_idx = 1

        # GeoNeMo: Markdown front matter must stay first. The header follows it and the
        # blank lines after it.
        if file_path is not None and file_path.suffix.lower() == ".md" and lines[0] == "---":
            try:
                insertion_line_idx = lines.index("---", 1) + 1
            except ValueError:
                insertion_line_idx = 0
            else:
                while (
                    insertion_line_idx < len(lines) - 1 and not lines[insertion_line_idx].strip()
                ):
                    insertion_line_idx += 1

        # Calculate character position and prefix content
        if insertion_line_idx == 0:
            # Insert at beginning of file
            return 0, ""
        else:
            # Calculate character position at the start of the insertion line
            char_pos = sum(len(line) + 1 for line in lines[:insertion_line_idx])  # +1 for newline
            prefix_content = content[:char_pos]
            return char_pos, prefix_content


# GeoNeMo: Docker parser directives (https://docs.docker.com/reference/dockerfile/#parser-directives).
DOCKER_DIRECTIVE = re.compile(r"^#\s*(?:syntax|escape|check)\s*=", re.IGNORECASE)


def _is_dockerfile(file_path: Path) -> bool:
    """GeoNeMo: Dockerfile, Dockerfile.<stage> and <name>.Dockerfile."""
    name = file_path.name
    return name == "Dockerfile" or name.startswith("Dockerfile.") or name.endswith(".Dockerfile")


def _separator(remaining_content: str) -> str:
    """GeoNeMo: a blank line separates the header from content; an empty file has none."""
    return "\n\n" if remaining_content else "\n"


def load_config(config_path: str) -> dict:
    """Load configuration from YAML or JSON file."""
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file, encoding="utf-8") as f:
        if config_path.endswith(".json"):
            return json.load(f)
        else:
            return yaml.safe_load(f)


def create_sample_config(output_path: str):
    """Create a sample configuration file."""
    sample_config = {
        "headers": {
            "copyright": "Copyright (c) 2024 Your Organization\nLicensed under the MIT License",
            "gpl": "This program is free software: you can redistribute it and/or modify\nit under the terms of the GNU General Public License as published by\nthe Free Software Foundation, either version 3 of the License, or\n(at your option) any later version.",
            "apache": 'Licensed under the Apache License, Version 2.0\n(the "License"); you may not use this file except in compliance with\nthe License. You may obtain a copy of the License at\n\nhttp://www.apache.org/licenses/LICENSE-2.0',
        },
        "comment_styles": {
            "python_docstring": {"type": "docstring", "wrapper": '"""'},
            "block_comment": {
                "type": "block",
                "prefix": "/*",
                "line_prefix": " * ",
                "suffix": " */",
            },
            "shell_comment": {"type": "line", "prefix": "#", "shebang": "#!/bin/bash"},
            "hash_comment": {"type": "line", "prefix": "#"},
            "notebook_metadata": {"type": "metadata"},
        },
        "extension_mappings": {
            ".py": {"header": "copyright", "comment_style": "python_docstring"},
            ".ipynb": {"header": "copyright", "comment_style": "notebook_metadata"},
            ".js": {"header": "copyright", "comment_style": "block_comment"},
            ".ts": {"header": "copyright", "comment_style": "block_comment"},
            ".jsx": {"header": "copyright", "comment_style": "block_comment"},
            ".tsx": {"header": "copyright", "comment_style": "block_comment"},
            ".sh": {"header": "copyright", "comment_style": "shell_comment"},
            ".bash": {"header": "copyright", "comment_style": "shell_comment"},
            ".c": {"header": "copyright", "comment_style": "block_comment"},
            ".cpp": {"header": "copyright", "comment_style": "block_comment"},
            ".h": {"header": "copyright", "comment_style": "block_comment"},
            ".hpp": {"header": "copyright", "comment_style": "block_comment"},
            ".yaml": {"header": "copyright", "comment_style": "hash_comment"},
            ".yml": {"header": "copyright", "comment_style": "hash_comment"},
        },
        "filename_mappings": {
            "Dockerfile": {"header": "copyright", "comment_style": "hash_comment"},
            "Makefile": {"header": "copyright", "comment_style": "hash_comment"},
            "CMakeLists.txt": {"header": "copyright", "comment_style": "hash_comment"},
        },
        "search_paths": ["."],
        "ignore_patterns": [
            "*.pyc",
            "*.pyo",
            "*.pyd",
            "__pycache__",
            ".git",
            ".svn",
            "node_modules",
            "*.min.js",
            "*.min.css",
            "build",
            "dist",
            "*.egg-info",
        ],
        "ignore_directories": [
            ".git",
            "__pycache__",
            "node_modules",
            ".pytest_cache",
            ".cache",
            "build",
            "dist",
        ],
        "backup": False,
        "dry_run": False,
        "header_conflict_action": "skip",  # Options: skip, prepend, replace, warn
        "header_conflict_patterns": [
            # Default patterns for detecting existing headers
            # You can customize these regex patterns
            # Note: Patterns are applied after shebangs
            "^\\s*(?:\"\"\"[\\s\\S]*?\"\"\"|'''[\\s\\S]*?''')",  # Python docstrings
            "^\\s*/\\*[\\s\\S]*?\\*/",  # Block comments
            "^\\s*#(?!!)[^\\n]*(?:\\n\\s*#(?!!)[^\\n]*)*",  # Shell/hash comments (excluding shebangs)
            "^\\s*//[^\\n]*(?:\\n\\s*//[^\\n]*)*",  # C++ style comments
            "^\\s*<!--[\\s\\S]*?-->",  # HTML comments
        ],
    }

    output_file = Path(output_path)

    if output_path.endswith(".json"):
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(sample_config, f, indent=2)
    else:
        with open(output_file, "w", encoding="utf-8") as f:
            yaml.dump(sample_config, f, default_flow_style=False, sort_keys=False)

    print(f"Sample configuration created: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Add headers to files based on their extensions. Supports regular source files with comment headers and Jupyter notebooks with metadata licensing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s -c config.yaml                    # Process files using config.yaml
  %(prog)s -c config.json --dry-run          # Dry run with config.json
  %(prog)s --create-sample config.yaml       # Create sample configuration
  %(prog)s -c config.yaml --backup           # Process files with backup
  %(prog)s -c config.yaml --conflict-action replace  # Replace existing headers

For Jupyter notebooks (.ipynb), the script adds SPDX license identifiers to the
notebook metadata rather than comment headers.
        """,
    )

    parser.add_argument("-c", "--config", help="Configuration file (YAML or JSON)")
    parser.add_argument(
        "--create-sample", help="Create a sample configuration file at the specified path"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show what would be done without making changes"
    )
    parser.add_argument(
        "--backup", action="store_true", help="Create backup files before modification"
    )
    parser.add_argument(
        "--conflict-action",
        choices=["skip", "prepend", "replace", "warn"],
        help="How to handle files with existing headers (overrides config)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    if args.create_sample:
        create_sample_config(args.create_sample)
        return

    if not args.config:
        print("Error: Configuration file is required. Use --create-sample to create one.")
        sys.exit(1)

    try:
        config = load_config(args.config)

        # Override config with command line options
        if args.dry_run:
            config["dry_run"] = True
        if args.backup:
            config["backup"] = True
        if args.conflict_action:
            config["header_conflict_action"] = args.conflict_action

        manager = FileHeaderManager(config)
        stats = manager.process_files()
        manager.print_summary(stats)

        # In dry-run mode, exit with error code if files need headers or have conflicts
        if config.get("dry_run", False):
            files_needing_headers = stats["processed"]
            files_with_errors = stats["errors"]
            files_skipped_due_to_conflicts = stats["skipped"]

            if (
                files_needing_headers > 0
                or files_with_errors > 0
                or files_skipped_due_to_conflicts > 0
            ):
                print("\nHEADER CHECK FAILED:")
                if files_needing_headers > 0:
                    print(f"  - {files_needing_headers} files need headers added")
                if files_with_errors > 0:
                    print(f"  - {files_with_errors} files had processing errors")
                if files_skipped_due_to_conflicts > 0:
                    print(
                        f"  - {files_skipped_due_to_conflicts} files were skipped due to header conflicts"
                    )
                print(
                    "Please run the script without --dry-run to fix these issues, or update existing headers manually."
                )
                sys.exit(1)
            else:
                print("\nHEADER CHECK PASSED: All files have correct headers.")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
