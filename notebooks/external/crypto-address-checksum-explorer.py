# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.23.8",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import re
    import marimo as mo

    return hashlib, mo, re


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cryptographic Address Checksum & Poisoning Explorer

    Many production forms and AI-agent pipelines validate blockchain addresses with **regular expressions alone**. Because regex only checks length and alphabet membership, single-character typos, homoglyph swaps, and vanity address-poisoning lookalikes pass silently.

    Use this interactive notebook to compare **regex-only validation** against **deterministic cryptographic checksum verification** (`Base58Check`, `Bech32` / `Bech32m`, and `Stellar StrKey CRC16-XModem`), and inspect prefix/suffix spoofing similarity.

    - Open 2,000-sample benchmark dataset (CC BY 4.0): [multichain-address-validation-dataset](https://github.com/1138014573/multichain-address-validation-dataset)
    - Multi-chain address specification reference: [AllSwap Address Validator](https://allswap.io/tools/address-validator)
    """)
    return


@app.cell
def _(hashlib):
    BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
    BASE32_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"

    def verify_base58check(addr: str) -> tuple[bool, str]:
        num = 0
        for ch in addr:
            idx = BASE58_ALPHABET.find(ch)
            if idx == -1:
                return False, "Non-Base58 character"
            num = num * 58 + idx
        raw = num.to_bytes((num.bit_length() + 7) // 8, "big") if num else b""
        pad = len(addr) - len(addr.lstrip("1"))
        decoded = b"\x00" * pad + raw
        if len(decoded) < 5:
            return False, "Payload too short"
        payload, checksum = decoded[:-4], decoded[-4:]
        digest = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
        return (checksum == digest), (
            "Valid double-SHA256 Base58Check"
            if checksum == digest
            else "Base58Check checksum mismatch"
        )

    def _bech32_polymod(values: list[int]) -> int:
        gen = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
        chk = 1
        for v in values:
            top = chk >> 25
            chk = ((chk & 0x1FFFFFF) << 5) ^ v
            for i in range(5):
                if (top >> i) & 1:
                    chk ^= gen[i]
        return chk

    def verify_bech32(addr: str) -> tuple[bool, str]:
        lower = addr.lower()
        if addr != lower and addr != addr.upper():
            return False, "Mixed-case Bech32 violation"
        pos = lower.rfind("1")
        if pos < 1 or pos + 7 > len(lower) or len(lower) > 90:
            return False, "Invalid Bech32 separator/length"
        hrp, data_part = lower[:pos], lower[pos + 1 :]
        data = []
        for ch in data_part:
            idx = BECH32_CHARSET.find(ch)
            if idx == -1:
                return False, "Invalid Bech32 character"
            data.append(idx)
        hrp_exp = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]
        mod = _bech32_polymod(hrp_exp + data)
        if mod == 1:
            return True, "Valid Bech32 (BIP-173)"
        if mod == 0x2BC830A3:
            return True, "Valid Bech32m (BIP-350)"
        return False, "Bech32/Bech32m BCH checksum mismatch"

    def verify_stellar_strkey(addr: str) -> tuple[bool, str]:
        if len(addr) not in (56, 69):
            return False, "Invalid StrKey length"
        bits = 0
        val = 0
        out = bytearray()
        for ch in addr:
            idx = BASE32_ALPHABET.find(ch)
            if idx == -1:
                return False, "Invalid Base32 character"
            val = (val << 5) | idx
            bits += 5
            if bits >= 8:
                out.append((val >> (bits - 8)) & 0xFF)
                bits -= 8
        if len(out) < 3:
            return False, "Decoded StrKey too short"
        payload, expected = out[:-2], int.from_bytes(out[-2:], "little")
        crc = 0x0000
        for b in payload:
            code = (crc >> 8) & 0xFF
            code ^= b & 0xFF
            code ^= code >> 4
            crc = ((crc << 8) ^ code ^ (code << 5) ^ (code << 7)) & 0xFFFF
        return (crc == expected), (
            "Valid CRC16-XModem StrKey"
            if crc == expected
            else "Stellar StrKey CRC16 mismatch"
        )

    return verify_base58check, verify_bech32, verify_stellar_strkey


@app.cell
def _(mo):
    presets = {
        "Bitcoin Bech32 (1-char typo)": (
            "bitcoin_bech32",
            "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
            "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t5",
        ),
        "TRON TRC-20 (1-char typo)": (
            "tron",
            "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb",
            "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwc",
        ),
        "Ethereum (vanity address poisoning)": (
            "evm",
            "0xdAC17F958D2ee523a2206206994597C13D831ec7",
            "0xdAC1a8B29F41c908221e330a79C0211aD831ec7",
        ),
        "Stellar StrKey (memo reminder + checksum)": (
            "stellar",
            "GBRPYHIL2CI3FNQ4BXLFMNDLFJUNPU2HY3ZMFSHONUCEOASW7QC7OX2H",
            "GBRPYHIL2CI3FNQ4BXLFMNDLFJUNPU2HY3ZMFSHONUCEOASW7QC7OX2I",
        ),
    }

    preset_picker = mo.ui.dropdown(
        options=list(presets.keys()),
        value="Bitcoin Bech32 (1-char typo)",
        label="Scenario Preset",
    )
    preset_picker
    return preset_picker, presets


@app.cell
def _(mo, preset_picker, presets):
    _chain, _legit, _cand = presets[preset_picker.value]
    legit_input = mo.ui.text(
        value=_legit, label="Trusted Reference Address", full_width=True
    )
    candidate_input = mo.ui.text(
        value=_cand, label="Candidate / Pasted Address", full_width=True
    )
    mo.vstack([legit_input, candidate_input])
    return candidate_input, legit_input


@app.cell
def _(
    candidate_input,
    legit_input,
    mo,
    preset_picker,
    presets,
    re,
    verify_base58check,
    verify_bech32,
    verify_stellar_strkey,
):
    chain_key = presets[preset_picker.value][0]
    regex_map = {
        "bitcoin_bech32": r"^bc1[0-9a-zA-Z]{25,87}$",
        "tron": r"^T[1-9A-HJ-NP-Za-km-z]{33}$",
        "evm": r"^0x[0-9a-fA-F]{40}$",
        "stellar": r"^[GM][A-Z2-7]{55}$",
    }

    def check_address(addr: str) -> tuple[bool, bool, str]:
        regex_ok = bool(re.match(regex_map[chain_key], addr))
        if not regex_ok:
            return False, False, "Failed regex syntax filter"
        if chain_key == "bitcoin_bech32":
            cs_ok, msg = verify_bech32(addr)
        elif chain_key == "tron":
            cs_ok, msg = verify_base58check(addr)
        elif chain_key == "stellar":
            cs_ok, msg = verify_stellar_strkey(addr)
        else:
            cs_ok, msg = True, "Hex syntax valid (EIP-55 requires Keccak-256)"
        return regex_ok, cs_ok, msg

    legit = legit_input.value.strip()
    cand = candidate_input.value.strip()
    l_rx, l_cs, l_msg = check_address(legit)
    c_rx, c_cs, c_msg = check_address(cand)

    prefix_match = legit[:6].lower() == cand[:6].lower()
    suffix_match = legit[-5:].lower() == cand[-5:].lower()
    spoof_risk = (legit.lower() != cand.lower()) and prefix_match and suffix_match

    rows = [
        {
            "Input": "Trusted Reference",
            "Regex Pass": l_rx,
            "Checksum Pass": l_cs,
            "Detail": l_msg,
        },
        {
            "Input": "Candidate / Pasted",
            "Regex Pass": c_rx,
            "Checksum Pass": c_cs,
            "Detail": c_msg,
        },
    ]

    mo.vstack(
        [
            mo.ui.table(rows, selection=None),
            mo.callout(
                f"Prefix/Suffix Spoof Risk: **{spoof_risk}** "
                f"(6-char prefix match: `{prefix_match}`, 5-char suffix match: `{suffix_match}`)"
                + (
                    " | **Custodial Memo Required** for Stellar exchange deposits."
                    if chain_key == "stellar"
                    else ""
                ),
                kind="warn" if (not c_cs or spoof_risk) else "success",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
