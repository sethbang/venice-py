#!/usr/bin/env python3
"""
Venice AI SDK - Minting an API Key with a Wallet
================================================

This example walks the wallet flow behind ``/api_keys/generate_web3_key``:

1. ``client.api_keys.get_web3_token(address=..., apiKeyType=...)`` fetches a token
   and a readable key-request ``message`` naming the wallet and the key type
   (``{success, data: {token, message}}``). Both expire after 15 minutes, and each
   token mints one key.
2. The wallet signs ``message`` with ``personal_sign``. Here the wallet is a
   throwaway one generated for this run, and the signature is verified locally.
3. ``client.api_keys.create_web3_key()`` posts the address, signature, token and
   the same key type. Only this step can create anything, so it runs only with
   ``VENICE_RUN_WEB3_MINT=1``.

Venice documents that it mints a key only for a wallet holding staked VVV on Base.
A throwaway wallet holds none, so with the opt-in set the expected answer is a 400
saying so, and a real mint stays unshown: it needs a staked wallet, which this
example never loads. Venice checks the signature before the stake, so that 400
also shows it accepted the signature; any other refusal fails the run. Should a mint ever succeed, the new key belongs to the
wallet's own account, which ``VENICE_API_KEY`` cannot manage, so it is requested as
an ADMIN key with a one-day expiry and a zero USD limit, and it deletes itself
before the script exits. That contradicts the docs, so the script then exits 1 even
when the deletion works, and it prints the key's id. No key secret or wallet key is
printed.

No API key is used. The client signs in as the throwaway wallet
(``VeniceClient(api_key="", auth=...)``), so no real credential is sent even when
``VENICE_API_KEY`` is set.

Install the optional extra first::

    pip install 'venice-py[x402]'

Cost: nothing is expected. Neither endpoint has a listed price, the spec marks both
as needing no authentication, signing is local, and the wallet has no funds to bill.

Exit status: ``0`` when every section that ran verified, ``1`` on a failure, and
``77`` with a ``SKIPPED:`` line when the x402 extra is missing.
"""

import asyncio
import os
import sys
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from venice_ai import VeniceClient
from venice_ai.exceptions import InvalidRequestError, VeniceError
from venice_ai.types.api import Web3CreateApiKeyRequest
from venice_ai.types.api.requests.api_keys import ConsumptionLimit

if TYPE_CHECKING:
    from eth_account.signers.local import LocalAccount

MINT_OPT_IN_ENV_VAR = "VENICE_RUN_WEB3_MINT"
EXIT_SKIPPED = 77


KEY_TYPE = "ADMIN"  # Only an ADMIN key can delete a key on the wallet's own account.
NO_STAKE_REFUSAL = "no staked VVV"


def sign_text(wallet: "LocalAccount", text: str) -> str:
    """``personal_sign`` over ``text``, as hex."""
    from eth_account.messages import encode_defunct

    signed = wallet.sign_message(encode_defunct(text=text))
    return "0x" + signed.signature.hex().removeprefix("0x")


def signer_of(text: str, signature: str) -> str:
    """The address that produced ``signature`` over ``text``."""
    from eth_account import Account
    from eth_account.messages import encode_defunct

    return Account.recover_message(encode_defunct(text=text), signature=signature)


def message_names_request(wallet: "LocalAccount", message: str) -> bool:
    """Check the key-request message names this wallet and the requested key type."""
    lines = message.splitlines()
    print(f"   {lines[0] if lines else '(empty message)'}")
    expected = {f"Wallet: {wallet.address}", f"Key type: {KEY_TYPE}"}
    missing = sorted(expected - set(lines))
    if missing:
        print(f"   ❌ The message does not contain: {', '.join(missing)}")
        return False
    print(f"   ✅ The message names this wallet and an {KEY_TYPE} key")
    return True


def signature_checks_out(wallet: "LocalAccount", message: str, signature: str) -> bool:
    """Check the signature recovers to the wallet, and not when the message differs."""
    recovered = signer_of(message, signature)
    print(f"   Recovered signer: {recovered}")
    if recovered != wallet.address:
        print(f"   ❌ The signature recovers to {recovered}, not {wallet.address}")
        return False
    if signer_of(message + "x", signature) == wallet.address:
        print("   ❌ The signature also verifies for a different message")
        return False
    print("   ✅ The signature matches this wallet and this message only")
    return True


async def delete_minted_key(secret: str, key_id: str) -> bool:
    """Delete a minted key with its own secret, and confirm it is gone."""
    async with VeniceClient(api_key=secret) as owner:
        try:
            result = await owner.api_keys.delete(api_key_id=key_id)
        except VeniceError as e:
            print(f"   ❌ Could not delete minted key {key_id}: {e}")
            return False
    if not result.success:
        print(f"   ❌ Deleting minted key {key_id} reported success=False")
        return False
    print(f"   ✅ Deleted minted key {key_id}")
    return True


async def mint_with_throwaway_wallet(
    client: VeniceClient, wallet: "LocalAccount", token: str, signature: str
) -> bool:
    """Post the signed request. A throwaway wallet should be refused for having no stake."""
    print("\n🪙 Asking Venice to Mint a Key (opted in)")
    print("-" * 50)

    request = Web3CreateApiKeyRequest(
        apiKeyType=KEY_TYPE,
        address=wallet.address,
        signature=signature,
        token=token,
        description="venice-sdk-example-web3",
        consumptionLimit=ConsumptionLimit(usd=0),
        limitPeriod="LIFETIME",
        expiresAt=(datetime.now(UTC) + timedelta(days=1)).date().isoformat(),
    )
    try:
        minted = await client.api_keys.create_web3_key(web3_key_request=request)
    except InvalidRequestError as e:
        if NO_STAKE_REFUSAL not in str(e):
            print(f"   ❌ Refused for another reason than the missing stake: {e}")
            return False
        print(f"   ✅ Signature accepted, then refused for the missing stake: {e}")
        print("   A real mint needs a wallet with staked VVV, so it stays unshown here.")
        return True
    except VeniceError as e:
        print(f"   ❌ Unexpected error: {type(e).__name__}: {e}")
        return False

    key = minted.data
    print(f"   ❌ A wallet with no stake was given key {key.id}, against the docs. Deleting it.")
    await delete_minted_key(key.apiKey, key.id)
    return False


async def main() -> int:
    """Run the wallet key flow. Returns the process exit status."""
    print("🚀 Venice AI Web3 API Key Flow")
    print("=" * 50)

    try:
        from eth_account import Account

        from venice_ai.auth.x402 import X402Auth
    except ImportError as e:
        print(f"SKIPPED: the x402 extra is not installed (pip install 'venice-py[x402]'): {e}")
        return EXIT_SKIPPED

    # Generated here and held only in memory, so no real wallet is ever involved.
    wallet = Account.create()
    auth = X402Auth(private_key=wallet.key.hex())

    # api_key="" keeps VENICE_API_KEY out of these requests.
    async with VeniceClient(api_key="", auth=auth) as client:
        print("\n🎟️ Fetching a Token and Key-Request Message")
        print("-" * 50)
        print(f"   Throwaway wallet: {wallet.address}")
        try:
            response = await client.api_keys.get_web3_token(
                address=wallet.address, apiKeyType=KEY_TYPE
            )
        except VeniceError as e:
            print(f"❌ get_web3_token() failed: {type(e).__name__}: {e}")
            return 1
        token, message = response.data.token, response.data.message
        print(f"   success: {response.success}")
        print(f"   token:   {len(token)} characters, {token.count('.') + 1} dot-separated parts")
        if not response.success or token.count(".") != 2 or not message:
            print("   ❌ Expected success=True, a three-part JWT and a message")
            return 1
        if not message_names_request(wallet, message):
            return 1

        print("\n✍️ Signing the Message Locally")
        print("-" * 50)
        signature = sign_text(wallet, message)
        if not signature_checks_out(wallet, message, signature):
            return 1

        if os.environ.get(MINT_OPT_IN_ENV_VAR) != "1":
            print(f"\nSection skipped: minting runs only with {MINT_OPT_IN_ENV_VAR}=1")
        elif not await mint_with_throwaway_wallet(client, wallet, token, signature):
            return 1

    print("\n✨ Web3 key flow completed.")
    print("\n💡 Key concepts demonstrated:")
    print("   - Fetching a token and key-request message with get_web3_token(address=...)")
    print("   - Signing the message with personal_sign and verifying the signer")
    print("   - create_web3_key() needs a wallet with staked VVV on Base")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(130)
    except VeniceError as e:
        print(f"\n❌ {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
