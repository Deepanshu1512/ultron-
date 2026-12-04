import pytest
import asyncio

def pytest_collection_modifyitems(config, items):
    for item in items:
        if "asyncio" in item.keywords:
            # Ensure the asyncio marker is registered
            item.add_marker(pytest.mark.asyncio)

def pytest_pyfunc_call(pyfuncitem):
    """Run async test functions without needing pytest-asyncio plugin."""
    if asyncio.iscoroutinefunction(pyfuncitem.function):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(pyfuncitem.function(**pyfuncitem.funcargs))
        finally:
            loop.close()
        return True
    return None
