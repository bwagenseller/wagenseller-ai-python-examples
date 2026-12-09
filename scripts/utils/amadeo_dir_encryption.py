"""
Directory Encryption/Decryption Utility using AmadeoEncryption (CS-27)

Encrypts or decrypts every file in a directory AND in every subdirectory below it. It is the directory version of
amadeo_encryption.py, built on the same AmadeoEncryption backend and the same passphrase + salt.

File names are hidden by default: 'tax_return_2025.pdf' is encrypted to a random name such as
'3f9c0a6e1b2d4c5e8a7f6b1c0d9e2a4b.enc' in the same folder, and the real name is stored INSIDE the encrypted data
(see amadeo_utils.misc_utils.encrypted_names). Folder names are hidden too: every folder BELOW the given one is
renamed to random hex, and its real name is kept in a small encrypted '.amadeo-dirname' file inside it (the
directory you pass keeps its name). File sizes, timestamps and the shape of the tree are still visible.
Files with hidden names can only be decrypted by this script - amadeo_encryption.py does not know the format.
--keep-names encrypts the older way instead ('<name>.enc', contents only, folders keep their names), which either
script can decrypt.

Usage:
    python amadeo_dir_encryption.py encrypt <absolute_directory> [--salt <salt_file>] [--keep-names] [--yes]
    python amadeo_dir_encryption.py decrypt <absolute_directory> [--salt <salt_file>] [--yes]

What it does:
    encrypt  Every file becomes '<random>.enc' ('<name>.enc' with --keep-names) and the plaintext original is
             deleted once the encrypted copy has been written and verified. The passphrase is typed twice.
             --salt given:   that salt is used, and copied into the directory (so a later decrypt finds it).
             --salt omitted: the directory's own salt is re-used - the first .salt file (alphabetically) at its top
                             level, the same one decrypt would pick - so new files can be added to an already
                             encrypted directory. If there is none, a new 'amadeo.salt' is generated there.
             Folders are renamed after all files are done, deepest first. A folder's name file is written and verified
             BEFORE the folder is renamed, so an interruption can never leave a random-named folder with no record of
             its real name (a folder left with its real name and a name file is finished by the next run).
    decrypt  Every .enc file gets its real name back - from inside the data when the name was hidden, otherwise by
             dropping '.enc' - and is deleted once the plaintext has been written and verified. Both kinds can be
             mixed in one folder. Hidden folders get their names back (deepest first) and lose their name file. The
             passphrase is typed once and checked against the first file, 3 attempts in all.
             --salt omitted: the first .salt file (alphabetically) at the top level of the directory is used.

Safety rules (a bug here could destroy files, so these are deliberate):
    * The directory must be an absolute path to a real directory (not a symlink), and never a dangerous one:
      '/'; a system directory or anything in one (/etc, /usr, /var, /boot, ...); a top-level folder such as /home,
      /media, /mnt or /tmp; any account's home directory, or a folder that contains one; a home's .ssh, .gnupg,
      .config, .local, .pki or .cache; a mount point (a whole drive or share); or a folder holding this script, its
      library or the Python environment running it. A folder INSIDE a home directory (e.g. ~/private) is fine.
    * Symbolic links are NEVER followed or touched - neither linked files nor linked directories - since they can
      point outside the directory. Sockets, FIFOs and device files are skipped too.
    * '.salt' files are never encrypted or decrypted, and neither are the marker files that tell indexers and media
      scanners to stay out of a folder (.trackerignore, .nomedia, .metadata_never_index, .plexignore) - encrypting
      one would switch that indexing back on.
    * encrypt skips files already ending in '.enc'; decrypt skips files not ending in '.enc'.
    * An existing output file is never overwritten; that file is reported as failed and left alone.
    * A name read out of an encrypted file or a folder's name file must be a plain name (no '/', '.' or '..'), so
      a crafted file cannot make decrypt write or rename anything anywhere but in place. A folder is only renamed
      within its own parent, and never onto something that already exists.
    * Output is written to a '<output>.amadeo-partial' temporary file, verified, then renamed into place - the
      original is deleted only after that. Leftover '.amadeo-partial' files (from a crash) are skipped and reported.
    * Before anything is changed, the number of files is shown and you are asked to confirm (unless --yes).
    * encrypt, on a directory that already holds .enc files: the passphrase is tried on a few of them first. If it
      unlocks none, you are warned (one folder would need two passphrases to decrypt) and asked whether to go on;
      with --yes the run stops instead.
    * A failure on one file does not stop the run; every failure is listed at the end (exit code 1).

Usage examples:

# Encrypt a folder, generating a new salt in it
python amadeo_dir_encryption.py encrypt /home/me/private

# Encrypt a folder but keep readable names ('notes.txt' -> 'notes.txt.enc')
python amadeo_dir_encryption.py encrypt /home/me/private --keep-names

# Encrypt a folder with an existing salt (it is copied into the folder)
python amadeo_dir_encryption.py encrypt /home/me/private --salt /secure/location/my.salt

# Decrypt a folder, using the .salt file inside it
python amadeo_dir_encryption.py decrypt /home/me/private

# Short flags, no confirmation prompt
python amadeo_dir_encryption.py d /home/me/private -s /secure/location/my.salt -y

Note: like amadeo_encryption.py, each file is read into memory whole (Fernet is not a streaming cipher), so a file
needs roughly three times its size in free RAM while it is processed.
"""

import getpass
import os
import re
import secrets
import shutil
import stat
import sys
from typing import Callable, List, Optional, Tuple

from cryptography.fernet import InvalidToken

from amadeo_utils.misc_utils.FileEncryption import AmadeoEncryption
from amadeo_utils.misc_utils.encrypted_names import NamedPayloadError, pack_named, unpack_named
from amadeo_utils.misc_utils.process_protection import protect_process_memory

# Re-used from the single-file script that sits next to this one (Python puts the script's own folder on sys.path).
from amadeo_encryption import get_passphrase

ENC_SUFFIX = ".enc"
SALT_SUFFIX = ".salt"
DEFAULT_SALT_NAME = "amadeo.salt"
# Suffix of the temporary file an output is written to before it is renamed into place. Distinctive on purpose, so
# that a leftover from a crash is recognised (and skipped) rather than encrypted on the next run.
PARTIAL_SUFFIX = ".amadeo-partial"
MAX_PASSPHRASE_ATTEMPTS = 3
# Marker files that tell an indexer or media scanner to skip their folder: GNOME Tracker, Android/media scanners,
# macOS Spotlight, Plex. They are left as they are - encrypting one would let that program index the folder again.
# (Nautilus' '.hidden' is deliberately NOT here: it lists file names in plain text, so it is encrypted.)
# The encrypted file inside a hidden folder that holds the folder's real name. Never encrypted or decrypted as a file.
DIR_MARKER = ".amadeo-dirname"
# What a hidden folder's name looks like (secrets.token_hex(16)); a folder with a name file and a name like this has
# already been hidden.
RANDOM_DIR_NAME = re.compile(r"^[0-9a-f]{32}$")
IGNORED_NAMES = frozenset({".trackerignore", ".nomedia", ".metadata_never_index", ".plexignore"})
# How many existing .enc files (the smallest ones, to keep it quick) a new encryption passphrase is tried against.
EXISTING_SAMPLE_SIZE = 3

# System directories: refused, and so is everything below them.
SYSTEM_TREES = ("/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/libx32", "/opt", "/proc", "/run",
                "/sbin", "/snap", "/sys", "/usr", "/var")
# Top-level folders that hold other people's or other drives' data: refused themselves; a folder inside them is fine.
TOP_LEVEL_AREAS = ("/home", "/media", "/mnt", "/srv", "/tmp", "/root")
# Folders directly inside a home directory whose loss would lock you out or break programs: refused with all below.
HOME_CRITICAL = (".ssh", ".gnupg", ".config", ".local", ".pki", ".cache")


class DirEncryptionError(Exception):
    """A problem that stops the run before any file is changed (bad directory, bad or ambiguous salt, ...)."""


def _within(parent: str, child: str) -> bool:
    """True if child is parent or below it. Both must already be resolved (os.path.realpath) absolute paths."""
    return os.path.commonpath([parent, child]) == parent


def _home_directories() -> List[str]:
    """
    The resolved home directory of every account on this machine (from the password database), plus the current
    user's own home. Accounts whose home is '/' are left out; '/' is refused on its own.
    """
    homes = {os.path.realpath(os.path.expanduser("~"))}
    try:
        import pwd  # Unix only; imported here so the rest of the module still loads elsewhere.
        for entry in pwd.getpwall():
            if os.path.isabs(entry.pw_dir):
                homes.add(os.path.realpath(entry.pw_dir))
    except ImportError:
        pass
    homes.discard(os.path.sep)
    return sorted(homes)


def dangerous_reason(root_real: str) -> Optional[str]:
    """
    Says why a directory must never be encrypted or decrypted as a whole, or returns None if it is acceptable.

    Args:
        root_real: The directory, already resolved with os.path.realpath.

    Returns:
        str or None: A human-readable reason for refusing, or None.
    """
    if root_real == os.path.sep:
        return "it is the filesystem root '/'"
    for tree in SYSTEM_TREES:
        if _within(os.path.realpath(tree), root_real):
            return f"it is a system directory, or inside one ({tree})"
    for area in TOP_LEVEL_AREAS:
        if root_real == os.path.realpath(area):
            return f"it is the top-level folder {area}; pick a folder inside it"
    for home in _home_directories():
        if _within(root_real, home):
            return f"it is, or contains, the home directory {home}; pick a folder inside it"
        for name in HOME_CRITICAL:
            if _within(os.path.join(home, name), root_real):
                return f"it is, or is inside, {os.path.join(home, name)} (keys/settings/programs)"
    # The tool must never encrypt itself, its library or the Python running it - that would also break decrypting.
    tool_paths = (("this script", __file__),
                  ("the amadeo_utils library", sys.modules[AmadeoEncryption.__module__].__file__),
                  ("the Python environment running this", sys.prefix))
    for label, path in tool_paths:
        if _within(root_real, os.path.realpath(path)):
            return f"it contains {label} ({os.path.realpath(path)})"
    if os.path.ismount(root_real):
        return "it is a mount point (a whole drive or network share); pick a folder inside it"
    return None


def validate_root(directory: str) -> str:
    """
    Checks that the directory is safe to work on and returns it normalised.

    Args:
        directory: The directory given on the command line.

    Returns:
        str: The normalised absolute path.

    Raises:
        DirEncryptionError: If the path is relative, missing, not a directory, a symlink, or dangerous (see
            dangerous_reason()).
    """
    if not os.path.isabs(directory):
        raise DirEncryptionError(f"The directory must be an absolute path: {directory}")
    root = os.path.normpath(directory)
    # Judge the resolved path: normpath keeps '//' as it is (POSIX allows it), and '/tmp/..' or a path through a
    # symlinked parent can land somewhere other than it looks.
    reason = dangerous_reason(os.path.realpath(root))
    if reason:
        raise DirEncryptionError(f"Refusing {root}: {reason}.")
    if os.path.islink(root):
        raise DirEncryptionError(f"The directory is a symbolic link; pass the real directory instead: {root}")
    if not os.path.isdir(root):
        raise DirEncryptionError(f"Not a directory (or it does not exist): {root}")
    return root


def is_inside(root_real: str, path: str) -> bool:
    """
    True if path (after resolving every symlink in it) is root_real or something below it.

    Args:
        root_real: os.path.realpath() of the directory being processed.
        path: The path to check.
    """
    path_real = os.path.realpath(path)
    return os.path.commonpath([root_real, path_real]) == root_real


def collect_files(root: str, mode: str) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Walks the directory tree and lists the files to encrypt or decrypt, without following any symlink.

    os.walk(followlinks=False) never descends into a symlinked directory; symlinked files are filtered out here with
    lstat, which looks at the link itself rather than its target. Every candidate is also checked to resolve to a
    location inside the directory, as a last line of defence.

    Args:
        root: The validated directory (see validate_root).
        mode: 'encrypt' or 'decrypt'.

    Returns:
        tuple: (files to process, sorted; [(skipped path, reason), ...] for the items worth telling the user about).
            Files skipped by the plain naming rules (.salt files, IGNORED_NAMES markers, already-.enc files when
            encrypting, non-.enc files when decrypting) are not listed as skipped - skipping them is the expected behaviour.
    """
    root_real = os.path.realpath(root)
    files = []
    skipped = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Sorting in place makes os.walk visit subdirectories in a stable order, so runs are repeatable.
        dirnames.sort()
        for dirname in list(dirnames):
            if os.path.islink(os.path.join(dirpath, dirname)):
                skipped.append((os.path.join(dirpath, dirname), "symbolic link to a directory (not followed)"))
                dirnames.remove(dirname)

        for filename in sorted(filenames):
            path = os.path.join(dirpath, filename)
            try:
                mode_bits = os.lstat(path).st_mode
            except OSError as e:
                skipped.append((path, f"could not be read: {e}"))
                continue
            if stat.S_ISLNK(mode_bits):
                skipped.append((path, "symbolic link (not followed)"))
                continue
            if not stat.S_ISREG(mode_bits):
                skipped.append((path, "not a regular file"))
                continue
            if filename.endswith(PARTIAL_SUFFIX):
                skipped.append((path, "leftover temporary file from an interrupted run - check it and delete it"))
                continue
            if filename.endswith(SALT_SUFFIX) or filename in IGNORED_NAMES or filename == DIR_MARKER:
                continue
            if mode == "encrypt" and filename.endswith(ENC_SUFFIX):
                continue
            if mode == "decrypt" and (not filename.endswith(ENC_SUFFIX) or filename == ENC_SUFFIX):
                continue
            if not is_inside(root_real, path):
                skipped.append((path, "resolves to a location outside the directory"))
                continue
            files.append(path)

    return files, skipped


def find_salt_files(root: str) -> List[str]:
    """
    Lists the .salt files at the top level of the directory (not in subdirectories), alphabetically.

    Symlinks are ignored, so a salt is never taken from outside the directory by accident.

    Args:
        root: The validated directory.
    """
    salts = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if name.endswith(SALT_SUFFIX) and not os.path.islink(path) and os.path.isfile(path):
            salts.append(path)
    return salts


def check_salt_file(salt_path: str) -> str:
    """
    Checks a salt file given with --salt and returns its absolute path.

    Args:
        salt_path: The path given on the command line.

    Raises:
        DirEncryptionError: If it is missing, not a regular file, or empty.
    """
    salt_path = os.path.abspath(salt_path)
    if not os.path.isfile(salt_path):
        raise DirEncryptionError(f"Salt file not found: {salt_path}")
    if os.path.getsize(salt_path) == 0:
        raise DirEncryptionError(f"Salt file is empty: {salt_path}")
    return salt_path


def plan_encrypt_salt(root: str, salt_arg: Optional[str]) -> Tuple[str, Optional[str]]:
    """
    Decides which salt file the encryption uses, and whether a supplied salt must be copied into the directory.

    Nothing is written here; the copy is made by apply_salt_copy() once the user has confirmed the run.

    Args:
        root: The validated directory.
        salt_arg: The --salt value, or None.

    Returns:
        tuple: (salt path to use for encryption, source to copy it from - or None when no copy is needed).
            Without --salt, and with no salt in the directory, the returned path does not exist yet;
            AmadeoEncryption generates it.

    Raises:
        DirEncryptionError: If --salt is invalid, or a different salt of the same name is already in the directory.
    """
    if salt_arg is None:
        # Re-use the directory's own salt (the same one a decrypt would pick), so one directory never ends up with
        # two salts - a later decrypt could only use one of them.
        existing = find_salt_files(root)
        if existing:
            if len(existing) > 1:
                print(f"⚠️  Several salt files found; using the first: {existing[0]}")
            return check_salt_file(existing[0]), None
        return os.path.join(root, DEFAULT_SALT_NAME), None

    source = check_salt_file(salt_arg)
    name = os.path.basename(source)
    # A copy that does not end in .salt would itself be encrypted next time, and not found by decrypt.
    if not name.endswith(SALT_SUFFIX):
        name += SALT_SUFFIX
    dest = os.path.join(root, name)

    if os.path.lexists(dest):
        if os.path.islink(dest) or not os.path.isfile(dest):
            raise DirEncryptionError(f"{dest} exists and is not a regular file; the salt cannot be copied there.")
        if os.path.samefile(source, dest):
            return dest, None
        with open(source, "rb") as f_src, open(dest, "rb") as f_dest:
            if f_src.read() == f_dest.read():
                return dest, None
        raise DirEncryptionError(f"A different salt file with the same name is already in the directory: {dest}")
    return dest, source


def apply_salt_copy(source: Optional[str], dest: str) -> None:
    """
    Copies a supplied salt into the directory (see plan_encrypt_salt). Does nothing when source is None.

    Args:
        source: The salt file given with --salt, or None.
        dest: Where the copy goes, inside the directory.
    """
    if source is not None:
        shutil.copy2(source, dest)
        print(f"📋 Copied salt file into the directory: {dest}")


def plan_decrypt_salt(root: str, salt_arg: Optional[str]) -> str:
    """
    Decides which salt file the decryption uses: --salt if given, else the first .salt file at the top level.

    Args:
        root: The validated directory.
        salt_arg: The --salt value, or None.

    Returns:
        str: The salt file's path.

    Raises:
        DirEncryptionError: If --salt is invalid, or none was given and the directory has no salt file.
    """
    if salt_arg is not None:
        return check_salt_file(salt_arg)
    salts = find_salt_files(root)
    if not salts:
        raise DirEncryptionError(f"No .salt file at the top level of {root}; pass one with --salt.")
    if len(salts) > 1:
        print(f"⚠️  Several salt files found; using the first: {salts[0]}")
    return check_salt_file(salts[0])


def _fsync_directory(path: str) -> None:
    """Flushes a directory entry change (a rename or delete) to disk. Best effort: some filesystems refuse it."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _read_and_sync(path: str) -> bytes:
    """Reads a file back after it was written, forcing it to disk first (fsync works on a read-only descriptor)."""
    with open(path, "rb") as f:
        os.fsync(f.fileno())
        return f.read()


def _remove_quietly(path: str) -> None:
    """Deletes a temporary file if it exists, ignoring errors (used when cleaning up after a failure)."""
    try:
        if os.path.lexists(path):
            os.remove(path)
    except OSError:
        pass


def _random_enc_path(directory: str) -> str:
    """
    A new '<32 random hex characters>.enc' path in the directory that is not taken (nor its temporary file).

    Args:
        directory: Where the encrypted file goes (the original's own folder).

    Raises:
        FileExistsError: In the practically impossible case that 10 random names in a row are taken.
    """
    for _ in range(10):
        candidate = os.path.join(directory, secrets.token_hex(16) + ENC_SUFFIX)
        if not os.path.lexists(candidate) and not os.path.lexists(candidate + PARTIAL_SUFFIX):
            return candidate
    raise FileExistsError(f"could not find a free random file name in {directory}")


def encrypt_one(crypto: AmadeoEncryption, path: str, hide_name: bool = True) -> str:
    """
    Encrypts one file and deletes the original once the encrypted copy is verified.

    Steps: encrypt to '<output>.amadeo-partial', read it back and decrypt it, check it matches what was encrypted byte
    for byte, copy the original's permissions, rename it to the output name, then delete the original.

    Args:
        crypto: An initialised AmadeoEncryption.
        path: The plaintext file.
        hide_name: True (default): the output gets a random name and the real file name is packed inside the
            encrypted data. False: the output is '<path>.enc' and holds the contents only (the older format).

    Returns:
        str: The encrypted file's path.

    Raises:
        Exception: Any failure; the original is untouched and the temporary file is removed.
    """
    output = _random_enc_path(os.path.dirname(path)) if hide_name else path + ENC_SUFFIX
    temp = output + PARTIAL_SUFFIX
    if os.path.lexists(output):
        raise FileExistsError(f"{output} already exists; not overwriting it")
    if os.path.lexists(temp):
        raise FileExistsError(f"{temp} already exists (left over from an interrupted run?)")

    try:
        with open(path, "rb") as f:
            plaintext = f.read()
        payload = pack_named(os.path.basename(path), plaintext) if hide_name else plaintext
        del plaintext  # Only the payload is needed from here on; don't hold two copies of a large file.
        crypto.encrypt_and_save(payload, temp)

        # Verify before anything is deleted: the written ciphertext must decrypt to exactly what was encrypted.
        _read_and_sync(temp)
        if crypto.load_and_decrypt(temp, return_type="bytes") != payload:
            raise ValueError("verification failed: the encrypted copy does not decrypt to the original")

        shutil.copymode(path, temp)
        os.replace(temp, output)
        _fsync_directory(os.path.dirname(output))
    except BaseException:
        _remove_quietly(temp)
        raise

    os.remove(path)
    return output


def decrypt_one(crypto: AmadeoEncryption, path: str) -> str:
    """
    Decrypts one .enc file back to its real name and deletes the .enc file once the plaintext is verified.

    The real name is the one stored inside the data (hidden-name files), or the file's own name without '.enc'
    (older, contents-only files). A stored name is checked to be a plain file name, so the output always lands in
    the .enc file's own folder. The plaintext is written to '<name>.amadeo-partial', created with the .enc file's permissions from the start (so
    it is never readable by more people than the encrypted file was), read back and compared, then renamed into place.

    Args:
        crypto: An initialised AmadeoEncryption.
        path: The encrypted file (must end in '.enc').

    Returns:
        str: The decrypted file's path.

    Raises:
        cryptography.fernet.InvalidToken: Wrong key for this file, or the file is corrupt/not one of ours.
        encrypted_names.NamedPayloadError: The stored name is unsafe or the header is damaged.
        Exception: Any other failure; the .enc file is untouched and the temporary file is removed.
    """
    stored_name, plaintext = unpack_named(crypto.load_and_decrypt(path, return_type="bytes"))
    if stored_name is None:
        output = path[:-len(ENC_SUFFIX)]
    else:
        output = os.path.join(os.path.dirname(path), stored_name)
    temp = output + PARTIAL_SUFFIX
    if os.path.lexists(output):
        raise FileExistsError(f"{output} already exists; not overwriting it")
    if os.path.lexists(temp):
        raise FileExistsError(f"{temp} already exists (left over from an interrupted run?)")

    try:
        permissions = stat.S_IMODE(os.stat(path).st_mode)
        # O_EXCL: fail rather than write through anything that appeared at this path in the meantime.
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, permissions)
        with os.fdopen(fd, "wb") as f:
            f.write(plaintext)
        if _read_and_sync(temp) != plaintext:
            raise ValueError("verification failed: the written file does not match the decrypted data")
        os.replace(temp, output)
        _fsync_directory(os.path.dirname(output))
    except BaseException:
        _remove_quietly(temp)
        raise

    os.remove(path)
    return output


def _has_marker(directory: str) -> bool:
    """True if the folder holds a folder-name file (a real file, not a symlink)."""
    marker = os.path.join(directory, DIR_MARKER)
    return os.path.isfile(marker) and not os.path.islink(marker)


def collect_dirs(root: str, mode: str) -> List[str]:
    """
    Lists the folders below root whose names should be hidden (encrypt) or restored (decrypt), deepest first.

    Deepest first means a folder is always renamed before its parent, so every path in the list stays valid while
    the list is worked through. The root itself is never included, and symlinked folders are neither listed nor
    entered.

    Args:
        root: The validated directory.
        mode: 'encrypt' - folders without a name file, plus folders that have one but still carry a readable name
            (an interrupted earlier run). 'decrypt' - folders with a name file.

    Returns:
        list: Folder paths, deepest first.
    """
    root_real = os.path.realpath(root)
    dirs = []
    for dirpath, dirnames, _ in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not os.path.islink(os.path.join(dirpath, d)))
        if dirpath == root or not is_inside(root_real, dirpath):
            continue
        has_marker = _has_marker(dirpath)
        if mode == "encrypt":
            if not has_marker or not RANDOM_DIR_NAME.match(os.path.basename(dirpath)):
                dirs.append(dirpath)
        elif has_marker:
            dirs.append(dirpath)
    dirs.sort(key=lambda p: (-p.count(os.sep), p))
    return dirs


def _read_marker(crypto: AmadeoEncryption, directory: str) -> str:
    """
    Decrypts a folder's name file and returns the (checked) real name.

    Raises:
        InvalidToken: Wrong key, or the file is corrupt.
        encrypted_names.NamedPayloadError: No name inside, a damaged header, or an unsafe name.
    """
    stored_name, _ = unpack_named(crypto.load_and_decrypt(os.path.join(directory, DIR_MARKER), return_type="bytes"))
    if stored_name is None:
        raise NamedPayloadError(f"{os.path.join(directory, DIR_MARKER)} holds no folder name")
    return stored_name


def hide_dir(crypto: AmadeoEncryption, path: str) -> str:
    """
    Hides one folder's name: stores the name in an encrypted name file inside it, then renames it to random hex.

    The name file is written to a temporary file, verified, and moved into place BEFORE the rename, so the real name
    is on disk whatever happens next. A folder that already has a name file for its current name (an interrupted
    run) is just renamed.

    Args:
        crypto: An initialised AmadeoEncryption.
        path: The folder (below the root, not a symlink).

    Returns:
        str: The folder's new path.

    Raises:
        Exception: Any failure; the folder keeps its name.
    """
    parent, name = os.path.split(path)
    marker = os.path.join(path, DIR_MARKER)
    if _has_marker(path):
        stored_name = _read_marker(crypto, path)
        if stored_name != name:
            raise ValueError(f"its name file holds a different name ({stored_name!r}); left as it is")
    else:
        if os.path.lexists(marker):
            raise FileExistsError(f"{marker} exists but is not a regular file")
        temp = marker + PARTIAL_SUFFIX
        if os.path.lexists(temp):
            raise FileExistsError(f"{temp} already exists (left over from an interrupted run?)")
        payload = pack_named(name, b"")
        try:
            crypto.encrypt_and_save(payload, temp)
            _read_and_sync(temp)
            if crypto.load_and_decrypt(temp, return_type="bytes") != payload:
                raise ValueError("verification failed: the folder name file does not decrypt to the name")
            os.replace(temp, marker)
            _fsync_directory(path)
        except BaseException:
            _remove_quietly(temp)
            raise

    for _ in range(10):
        new_path = os.path.join(parent, secrets.token_hex(16))
        if not os.path.lexists(new_path):
            break
    else:
        raise FileExistsError(f"could not find a free random folder name in {parent}")
    os.rename(path, new_path)
    _fsync_directory(parent)
    return new_path


def reveal_dir(crypto: AmadeoEncryption, path: str) -> str:
    """
    Restores one hidden folder's real name (from its name file) and then deletes the name file.

    Args:
        crypto: An initialised AmadeoEncryption.
        path: The hidden folder.

    Returns:
        str: The folder's restored path.

    Raises:
        Exception: Any failure (wrong key, unsafe name, the real name already taken); the folder is left hidden.
    """
    parent = os.path.dirname(path)
    target = os.path.join(parent, _read_marker(crypto, path))
    if target != path:
        if os.path.lexists(target):
            raise FileExistsError(f"{target} already exists; not renaming onto it")
        os.rename(path, target)
        _fsync_directory(parent)
    os.remove(os.path.join(target, DIR_MARKER))
    return target


def process_dirs(crypto: AmadeoEncryption, dirs: List[str], mode: str) -> Tuple[int, List[Tuple[str, str]]]:
    """
    Hides (encrypt) or restores (decrypt) each folder's name in turn, deepest first, carrying on past failures.

    Args:
        crypto: An initialised AmadeoEncryption.
        dirs: The folders from collect_dirs().
        mode: 'encrypt' or 'decrypt'.

    Returns:
        tuple: (number of folders done, [(path, error message), ...] for the ones that failed).
    """
    done = 0
    failures = []
    for index, path in enumerate(dirs, start=1):
        try:
            result = hide_dir(crypto, path) if mode == "encrypt" else reveal_dir(crypto, path)
            done += 1
            print(f"  [folder {index}/{len(dirs)}] ✓ {path} → {os.path.basename(result)}")
        except InvalidToken:
            failures.append((path, "its name file needs another passphrase/salt, or is corrupt"))
            print(f"  [folder {index}/{len(dirs)}] ❌ {path}")
        except Exception as e:
            failures.append((path, str(e) or type(e).__name__))
            print(f"  [folder {index}/{len(dirs)}] ❌ {path}")
    return done, failures


def unlock_for_decrypt(salt_path: str, first_file: str,
                       ask: Optional[Callable[[str], str]] = None,
                       attempts: int = MAX_PASSPHRASE_ATTEMPTS) -> Optional[AmadeoEncryption]:
    """
    Asks for the passphrase (once per attempt) and checks it by decrypting the first file in memory.

    Args:
        salt_path: The salt file (must exist - AmadeoEncryption would otherwise create a new one).
        first_file: The first .enc file; it is only read, never changed.
        ask: The prompt function; None means getpass.getpass, looked up at call time so tests can replace it.
        attempts: How many tries the user gets.

    Returns:
        AmadeoEncryption: Initialised with the right key, or None if every attempt failed.
    """
    ask = ask or getpass.getpass
    for attempt in range(1, attempts + 1):
        passphrase = ask("🔑 Enter passphrase: ")
        print("⏳ Checking passphrase...")
        crypto = AmadeoEncryption(passphrase, salt_path)
        try:
            crypto.load_and_decrypt(first_file, return_type="bytes")
            print("✓ Passphrase accepted")
            return crypto
        except InvalidToken:
            remaining = attempts - attempt
            print(f"❌ Wrong passphrase (or {os.path.basename(first_file)} is corrupt). "
                  f"{remaining} attempt(s) left." if remaining else
                  "❌ Wrong passphrase (or the first file is corrupt). No attempts left.")
    return None


def _decrypts(crypto: AmadeoEncryption, path: str) -> bool:
    """True if crypto's key decrypts the file; False for a wrong key, a foreign/corrupt file or a read error."""
    try:
        crypto.load_and_decrypt(path, return_type="bytes")
        return True
    except (InvalidToken, OSError):
        return False


def check_against_existing(passphrase: str, salt_path: str, existing: List[str], assume_yes: bool,
                           sample: int = EXISTING_SAMPLE_SIZE) -> bool:
    """
    Before encrypting into a directory that already holds .enc files, checks the new passphrase unlocks them.

    The passphrase is tried on the `sample` smallest existing .enc files (several, since one may be a foreign file
    that merely ends in .enc); one success is enough. Nothing is written: the salt is only read.

    Args:
        passphrase: The passphrase just typed for this encryption.
        salt_path: The salt the encryption will use (the --salt source when it is still to be copied in).
        existing: The .enc files already in the directory (collect_files(root, 'decrypt')).
        assume_yes: --yes was given; a mismatch then stops the run instead of asking.
        sample: How many files to try.

    Returns:
        bool: True to go on, False to stop.
    """
    if not existing:
        return True
    if not os.path.exists(salt_path):
        print(f"⚠️  This directory already holds {len(existing)} .enc file(s), but the salt {salt_path} does not "
              f"exist yet - so they were encrypted with some other salt, and a later decrypt of this folder will "
              f"not unlock them together with the new files.")
    else:
        print("⏳ Checking the passphrase against the files already encrypted here...")
        crypto = AmadeoEncryption(passphrase, salt_path)  # The salt exists, so this only reads it.
        smallest = sorted(existing, key=lambda p: (os.path.getsize(p), p))[:sample]
        if any(_decrypts(crypto, path) for path in smallest):
            print("✓ Passphrase matches the files already encrypted here")
            return True
        print(f"⚠️  This passphrase does not unlock the files already encrypted in this directory (tried "
              f"{len(smallest)} of {len(existing)}). Going on would leave the folder needing two passphrases.")
    if assume_yes:
        print("--yes was given, so stopping rather than mixing passphrases or salts.")
        return False
    return confirm("Encrypt with this passphrase anyway? [y/N] ")


def process_files(crypto: AmadeoEncryption, files: List[str], mode: str,
                  hide_names: bool = True) -> Tuple[int, List[Tuple[str, str]]]:
    """
    Encrypts or decrypts each file in turn, carrying on past failures.

    Args:
        crypto: An initialised AmadeoEncryption.
        files: The files from collect_files().
        mode: 'encrypt' or 'decrypt'.
        hide_names: encrypt only - give the encrypted files random names (see encrypt_one).

    Returns:
        tuple: (number of files done, [(path, error message), ...] for the ones that failed).
    """
    done = 0
    failures = []
    for index, path in enumerate(files, start=1):
        try:
            result = encrypt_one(crypto, path, hide_names) if mode == "encrypt" else decrypt_one(crypto, path)
            done += 1
            print(f"  [{index}/{len(files)}] ✓ {path} → {os.path.basename(result)}")
        except InvalidToken:
            failures.append((path, "wrong key for this file (encrypted with another passphrase/salt?) or corrupt"))
            print(f"  [{index}/{len(files)}] ❌ {path}")
        except Exception as e:
            failures.append((path, str(e) or type(e).__name__))
            print(f"  [{index}/{len(files)}] ❌ {path}")
    return done, failures


def print_report(mode: str, done: int, failures: List[Tuple[str, str]], skipped: List[Tuple[str, str]],
                 dirs_done: int = 0) -> None:
    """
    Prints the end-of-run summary: counts, then every skipped item and every failure with its reason.

    Args:
        mode: 'encrypt' or 'decrypt'.
        done: Files processed successfully.
        failures: [(path, error)] from process_files() and process_dirs().
        skipped: [(path, reason)] from collect_files().
        dirs_done: Folders whose names were hidden / restored.
    """
    print()
    print("=" * 60)
    print(f"{'Encrypted' if mode == 'encrypt' else 'Decrypted'}: {done} file(s)   "
          f"Folder names {'hidden' if mode == 'encrypt' else 'restored'}: {dirs_done}   Failed: {len(failures)}   "
          f"Skipped: {len(skipped)}")
    if skipped:
        print("\nSkipped (left untouched):")
        for path, reason in skipped:
            print(f"  ⏭  {path} - {reason}")
    if failures:
        print("\nFailed (left untouched):")
        for path, error in failures:
            print(f"  ❌ {path} - {error}")


def parse_args(argv: List[str]) -> Tuple[str, str, Optional[str], bool, bool]:
    """
    Parses the command line (same hand-rolled style as amadeo_encryption.py).

    Args:
        argv: sys.argv.

    Returns:
        tuple: (mode 'encrypt'/'decrypt', directory, salt path or None, skip-confirmation flag, hide-names flag).
    """
    if len(argv) < 3:
        print(__doc__)
        sys.exit(1)

    command = argv[1].lower()
    commands = {"encrypt": "encrypt", "e": "encrypt", "decrypt": "decrypt", "d": "decrypt"}
    if command not in commands:
        print("❌ Invalid command. Use 'encrypt' or 'decrypt'")
        sys.exit(1)

    directory = argv[2]
    salt_path = None
    assume_yes = False
    hide_names = True
    i = 3
    while i < len(argv):
        arg = argv[i]
        if arg in ("--salt", "-s"):
            if i + 1 >= len(argv):
                print("❌ --salt requires a path argument")
                sys.exit(1)
            salt_path = argv[i + 1]
            i += 2
        elif arg in ("--yes", "-y"):
            assume_yes = True
            i += 1
        elif arg == "--keep-names" and commands[command] == "encrypt":  # files AND folders
            hide_names = False
            i += 1
        else:
            print(f"❌ Unexpected argument: {arg}")
            sys.exit(1)

    return commands[command], directory, salt_path, assume_yes, hide_names


def confirm(question: str) -> bool:
    """Asks a yes/no question; anything but 'y' or 'yes' (including end of input) is a no."""
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main() -> None:
    """Main CLI interface: validate everything, confirm, ask for the passphrase, process, report."""
    mode, directory, salt_arg, assume_yes, hide_names = parse_args(sys.argv)
    # File names may not be valid UTF-8 (Linux allows any bytes); print them escaped rather than crash mid-run.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    # Everything that can be checked is checked before the passphrase is asked for or any file is changed.
    try:
        root = validate_root(directory)
        files, skipped = collect_files(root, mode)
        dirs = collect_dirs(root, mode) if (mode == "decrypt" or hide_names) else []
        if mode == "encrypt":
            salt_path, salt_copy_source = plan_encrypt_salt(root, salt_arg)
        else:
            salt_path, salt_copy_source = plan_decrypt_salt(root, salt_arg), None
    except DirEncryptionError as e:
        print(f"❌ {e}")
        sys.exit(1)

    verb = "encrypt" if mode == "encrypt" else "decrypt"
    print(f"📁 Directory: {root}")
    if salt_copy_source:
        print(f"📋 Salt file: {salt_copy_source} (will be copied to {salt_path})")
    elif os.path.exists(salt_path):
        print(f"📋 Salt file: {salt_path}")
    else:
        print(f"📋 Will create salt file: {salt_path}")
    if skipped:
        print(f"⏭  {len(skipped)} item(s) will be skipped (symlinks, special or leftover files; listed at the end)")

    if mode == "decrypt" and _has_marker(root):
        print("ℹ️  This folder's own name is hidden too; run decrypt on its parent folder to restore that as well.")

    if not files and not dirs:
        print(f"Nothing to {verb}.")
        print_report(mode, 0, [], skipped)
        return

    print(f"📊 {len(files)} file(s) to {verb}, including subdirectories. "
          f"{'Originals' if mode == 'encrypt' else 'The .enc files'} are deleted once each output is verified.")
    if dirs:
        print(f"📂 {len(dirs)} folder name(s) to {'hide' if mode == 'encrypt' else 'restore'}.")
    if mode == "encrypt":
        print("🙈 File and folder names will be hidden (random names; real names are stored encrypted)."
              if hide_names else "📛 File and folder names will be kept ('<name>.enc').")
    if not assume_yes and not confirm(f"Continue and {verb} {len(files)} file(s), {len(dirs)} folder(s)? [y/N] "):
        print("Cancelled; nothing was changed.")
        return

    # Before the passphrase (and any plaintext) exists in memory: no core dump, no same-user memory reads (CS-25).
    protect_process_memory()
    print()

    if mode == "encrypt":
        passphrase = get_passphrase(confirm=True)
        print()
        existing, _ = collect_files(root, "decrypt")
        existing += [os.path.join(d, DIR_MARKER) for d in collect_dirs(root, "decrypt")]
        if not check_against_existing(passphrase, salt_copy_source or salt_path, existing, assume_yes):
            print("Cancelled; nothing was changed.")
            sys.exit(1)
        try:
            apply_salt_copy(salt_copy_source, salt_path)
            print("⏳ Initializing encryption...")
            crypto = AmadeoEncryption(passphrase, salt_path)
        except OSError as e:
            # E.g. the directory is not writable, so the salt cannot be written; no file has been touched yet.
            print(f"❌ Could not set up the salt file {salt_path}: {e}")
            sys.exit(1)
        print("✓ Encryption initialized")
    else:
        # Any of our encrypted files will do for the check - a folder's name file when there are no .enc files.
        crypto = unlock_for_decrypt(salt_path, files[0] if files else os.path.join(dirs[0], DIR_MARKER))
        if crypto is None:
            print("❌ Giving up after 3 attempts; nothing was changed.")
            sys.exit(1)

    print(f"\n{'🔒 Encrypting' if mode == 'encrypt' else '🔓 Decrypting'}...")
    done, failures = process_files(crypto, files, mode, hide_names)
    # Folders after files (the file paths above were collected with the folders' current names), deepest first.
    dirs_done, dir_failures = process_dirs(crypto, dirs, mode)
    failures += dir_failures
    print_report(mode, done, failures, skipped, dirs_done)

    if failures:
        sys.exit(1)
    print("\n✨ Done!")


if __name__ == "__main__":
    main()
