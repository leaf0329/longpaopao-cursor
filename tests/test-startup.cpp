// From an MSVC developer prompt:
// cl /std:c++20 /EHsc /utf-8 tests\test-startup.cpp /Febuild\test-startup.exe /Fobuild\test-startup.obj
// All registry operations use this in-memory substitute.
#include <windows.h>
#include <cassert>
#include <cstring>
#include <string>
#include <cstdio>

static std::wstring exe = L"D:\\龙泡泡 版本 1\\ShuBeanCursorDesktop.exe";
static std::wstring entry;
static int warnings = 0;
static bool denied = false;

static DWORD modulePath(HMODULE, wchar_t* path, DWORD capacity) {
    DWORD n = static_cast<DWORD>(exe.copy(path, capacity));
    if (n < capacity) path[n] = 0;
    return n;
}

static void checkKey(HKEY root, LPCWSTR key, LPCWSTR name) {
    assert(root == HKEY_CURRENT_USER);
    assert(!wcscmp(key, L"Software\\Microsoft\\Windows\\CurrentVersion\\Run"));
    assert(!wcscmp(name, L"ShuBeanCursorDesktop"));
}

static LSTATUS readValue(HKEY root, LPCWSTR key, LPCWSTR name, DWORD flags, DWORD*, void* out, DWORD* bytes) {
    checkKey(root, key, name);
    assert(flags == RRF_RT_REG_SZ);
    if (entry.empty()) return ERROR_FILE_NOT_FOUND;
    DWORD size = static_cast<DWORD>((entry.size() + 1) * sizeof(wchar_t));
    if (*bytes < size) return ERROR_MORE_DATA;
    std::memcpy(out, entry.c_str(), size);
    *bytes = size;
    return ERROR_SUCCESS;
}

static LSTATUS writeValue(HKEY root, LPCWSTR key, LPCWSTR name, DWORD type, const void* data, DWORD bytes) {
    checkKey(root, key, name);
    if (denied) return ERROR_ACCESS_DENIED;
    assert(type == REG_SZ);
    entry = static_cast<LPCWSTR>(data);
    assert(bytes == (entry.size() + 1) * sizeof(wchar_t));
    return ERROR_SUCCESS;
}

static LSTATUS deleteValue(HKEY root, LPCWSTR key, LPCWSTR name) {
    checkKey(root, key, name);
    if (denied) return ERROR_ACCESS_DENIED;
    entry.clear();
    return ERROR_SUCCESS;
}

#define GetModuleFileNameW modulePath
#define RegGetValueW readValue
#define RegSetKeyValueW writeValue
#define RegDeleteKeyValueW deleteValue
#define MessageBoxW(...) (++warnings)
#include "../src/startup.h"

int main() {
    using namespace shu::startup;
    assert(!query().enabled && !query().error && entry.empty());
    toggle(nullptr);
    assert(entry == L"\"" + exe + L"\" --startup" && query().enabled);
    denied = true;
    toggle(nullptr);
    assert(query().enabled && warnings == 1);
    denied = false;
    toggle(nullptr);
    assert(entry.empty() && !query().enabled);
    denied = true;
    toggle(nullptr);
    assert(entry.empty() && warnings == 2);
    denied = false;
    entry = L"other.exe";
    toggle(nullptr);
    assert(entry == L"other.exe" && warnings == 3);
    entry.clear();
    exe.assign(300, L'x');
    toggle(nullptr);
    assert(entry.empty() && warnings == 4);
    std::puts("PASS: opt-in, Unicode, quoting, removal, denial, collision and overlong commands");
}
