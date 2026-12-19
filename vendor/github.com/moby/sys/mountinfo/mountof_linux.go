package mountinfo

import (
	"fmt"
	"os"
	"runtime"

	"golang.org/x/sys/unix"
)

func mountOf(path string) (*Info, error) {
	// Make sure the mount namespace does not change in between the calls.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	// Use AT_NO_AUTOMOUNT to be consistent with Mounted.
	const flags = unix.AT_NO_AUTOMOUNT
	var st unix.Statx_t
	err := unix.Statx(unix.AT_FDCWD, path, flags, unix.STATX_MNT_ID_UNIQUE, &st)
	if err != nil {
		if !isUnsupported(err) {
			return nil, &os.PathError{Op: "statx", Path: path, Err: err}
		}
		// No statx (or blocked by seccomp).
		return mountOfByParentsSlow(path)
	}

	// Fast path: statx + statmount (Linux 6.8+, all Info fields need 6.13+).
	if st.Mask&unix.STATX_MNT_ID_UNIQUE != 0 {
		info, err := statmount(st.Mnt_id)
		if !isUnsupported(err) {
			return info, err
		}
		return mountOfUnique(path)
	}

	// Slower path: statx + mountinfo by mount ID (Linux 5.8+).
	if st.Mask&unix.STATX_MNT_ID != 0 {
		return mountOfByID(int(st.Mnt_id))
	}

	// Slowest path.
	return mountOfByParentsSlow(path)
}

// mountOfUnique is used when the kernel supports unique mount IDs, but not
// (all the needed features of) statmount. It gets Info from mountinfo, and
// adds UniqueID to it.
func mountOfUnique(path string) (*Info, error) {
	// Use a file descriptor, so that both IDs are of the same mount, and
	// the mount can not go away (and its ID can not be reused).
	fd, err := unix.Open(path, unix.O_PATH|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, &os.PathError{Op: "open", Path: path, Err: err}
	}
	defer unix.Close(fd)

	const flags = unix.AT_EMPTY_PATH | unix.AT_NO_AUTOMOUNT
	var st unix.Statx_t
	if err := unix.Statx(fd, "", flags, unix.STATX_MNT_ID_UNIQUE, &st); err != nil {
		return nil, &os.PathError{Op: "statx", Path: path, Err: err}
	}
	uniqueID := st.Mnt_id
	if err := unix.Statx(fd, "", flags, unix.STATX_MNT_ID, &st); err != nil {
		return nil, &os.PathError{Op: "statx", Path: path, Err: err}
	}
	info, err := mountOfByID(int(st.Mnt_id))
	if err != nil {
		return nil, err
	}
	info.UniqueID = uniqueID
	return info, nil
}

// mountOfByID returns Info of a mount with a given (non-unique) mount ID.
func mountOfByID(id int) (*Info, error) {
	mounts, err := GetMounts(func(m *Info) (skip, stop bool) {
		return m.ID != id, m.ID == id
	})
	if err != nil {
		return nil, err
	}
	if len(mounts) == 0 {
		// Unmounted since statx.
		return nil, fmt.Errorf("mount ID %d: %w", id, unix.ENOENT)
	}
	return mounts[0], nil
}
