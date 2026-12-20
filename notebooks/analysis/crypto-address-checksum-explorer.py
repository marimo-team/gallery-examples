# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "veerswap-address-validator>=1.0.0",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from veerswap_address_validator import (
        MEMO_NETWORKS,
        SUPPORTED_NETWORKS,
        requires_memo,
        validate_transfer,
    )

    return MEMO_NETWORKS, SUPPORTED_NETWORKS, mo, requires_memo, validate_transfer


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        # Multi-Chain Crypto Address & Destination-Tag Explorer

        An interactive, zero-API-key notebook demonstrating offline address format validation
        and destination-tag / memo safety checks across 25+ blockchains using the MIT-licensed
        [`veerswap-address-validator`](https://pypi.org/project/veerswap-address-validator/)
        library maintained by [VeerSwap](https://veerswap.com/).
        """
    )
    return


@app.cell
def _(SUPPORTED_NETWORKS, mo):
    network_picker = mo.ui.dropdown(
        options=sorted(SUPPORTED_NETWORKS),
        value="XRP",
        label="Network",
    )
    address_input = mo.ui.text(
        value="rEb8TK3gBgk5auZkwc6sHnwrGVJH8DuaLh",
        label="Address",
        full_width=True,
    )
    memo_input = mo.ui.text(
        value="104829102",
        label="Destination Tag / Memo (optional)",
        full_width=True,
    )
    mo.vstack([network_picker, address_input, memo_input])
    return address_input, memo_input, network_picker


@app.cell
def _(address_input, memo_input, mo, network_picker, validate_transfer):
    result = validate_transfer(
        network=network_picker.value,
        address=address_input.value,
        memo=memo_input.value or None,
        require_memo_when_supported=True,
    )
    badge = "VALID" if result["valid"] else "INVALID"
    mo.md(
        f"""
        ### Pre-Flight Result: `{badge}`

        - **Network**: `{result["network"]}`
        - **Requires Destination Tag / Memo**: `{result["requires_memo"]}`
        - **Errors**: `{result["errors"] or "None"}`
        """
    )
    return (result,)


if __name__ == "__main__":
    app.run()
