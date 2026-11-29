# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline regression coverage for consent navigation policy."""

import unittest

from geonemo.core.access.consent import consent_policy


class ConsentPolicyTests(unittest.TestCase):
    def test_callback_origins_are_exact_and_exclude_paths_queries(self):
        for callback, origin in [
            ("http://127.0.0.1:51859/callback/random", "http://127.0.0.1:51859"),
            ("http://localhost:8765/callback", "http://localhost:8765"),
            ("http://[::1]:8765/callback", "http://[::1]:8765"),
            ("https://client.example/callback?state=opaque", "https://client.example"),
            ("https://client.example:9443/callback;ignored", "https://client.example:9443"),
        ]:
            with self.subTest(callback=callback):
                self.assertEqual(
                    consent_policy(callback),
                    f"default-src 'none'; form-action 'self' {origin}; frame-ancestors 'none'",
                )

    def test_unsafe_callback_sources_fail_closed(self):
        for callback in [
            "http://external.example/callback",
            "https://user:password@client.example/callback",
            "https://client.example/callback#fragment",
            "javascript:alert(1)",
            "https://client.example;script-src/callback",
            "https://client.example\n/callback",
            "https://*.example/callback",
            "https://client.example:*/callback",
            "/callback",
        ]:
            with self.subTest(callback=callback), self.assertRaises(ValueError):
                consent_policy(callback)
