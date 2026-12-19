package sys

import (
	"bytes"
	"errors"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	LISTMOUNT_REVERSE = 0x1
	LSMT_ROOT         = 0xffffffffffffffff

	STATMOUNT_BY_FD          = 0x1
	STATMOUNT_FS_SUBTYPE     = 0x100
	STATMOUNT_FS_TYPE        = 0x20
	STATMOUNT_MNT_BASIC      = 0x2
	STATMOUNT_MNT_GIDMAP     = 0x4000
	STATMOUNT_MNT_NS_ID      = 0x40
	STATMOUNT_MNT_OPTS       = 0x80
	STATMOUNT_MNT_POINT      = 0x10
	STATMOUNT_MNT_ROOT       = 0x8
	STATMOUNT_MNT_UIDMAP     = 0x2000
	STATMOUNT_OPT_ARRAY      = 0x400
	STATMOUNT_OPT_SEC_ARRAY  = 0x800
	STATMOUNT_PROPAGATE_FROM = 0x4
	STATMOUNT_SB_BASIC       = 0x1
	STATMOUNT_SB_SOURCE      = 0x200
	STATMOUNT_SUPPORTED_MASK = 0x1000
)

// MntIdReq is struct mnt_id_req from linux/mount.h.
type MntIdReq struct {
	Size  uint32
	Fd    uint32
	Id    uint64
	Param uint64
	Ns_id uint64
}

const SizeofMntIdReq = 0x20

// rawStatmount is struct statmount from linux/mount.h (without the
// flexible array member).
type rawStatmount struct {
	Size              uint32
	Mnt_opts          uint32
	Mask              uint64
	Sb_dev_major      uint32
	Sb_dev_minor      uint32
	Sb_magic          uint64
	Sb_flags          uint32
	Fs_type           uint32
	Mnt_id            uint64
	Mnt_parent_id     uint64
	Mnt_id_old        uint32
	Mnt_parent_id_old uint32
	Mnt_attr          uint64
	Mnt_propagation   uint64
	Mnt_peer_group    uint64
	Mnt_master        uint64
	Propagate_from    uint64
	Mnt_root          uint32
	Mnt_point         uint32
	Mnt_ns_id         uint64
	Fs_subtype        uint32
	Sb_source         uint32
	Opt_num           uint32
	Opt_array         uint32
	Opt_sec_num       uint32
	Opt_sec_array     uint32
	Supported_mask    uint64
	Mnt_uidmap_num    uint32
	Mnt_uidmap        uint32
	Mnt_gidmap_num    uint32
	Mnt_gidmap        uint32
	_                 [43]uint64
}

const sizeofRawStatmount = 0x200

func errnoErr(e unix.Errno) error {
	if e == 0 {
		return nil
	}
	return e
}

func listmount(req *MntIdReq, mntIDs []uint64, flags uint) (int, error) {
	var p unsafe.Pointer
	if len(mntIDs) > 0 {
		p = unsafe.Pointer(&mntIDs[0])
	}
	r0, _, e := unix.Syscall6(unix.SYS_LISTMOUNT, uintptr(unsafe.Pointer(req)), uintptr(p), uintptr(len(mntIDs)), uintptr(flags), 0, 0)
	return int(r0), errnoErr(e)
}

func statmount(req *MntIdReq, buf []byte, flags uint) error {
	var p unsafe.Pointer
	if len(buf) > 0 {
		p = unsafe.Pointer(&buf[0])
	}
	_, _, e := unix.Syscall6(unix.SYS_STATMOUNT, uintptr(unsafe.Pointer(req)), uintptr(p), uintptr(len(buf)), uintptr(flags), 0, 0)
	return errnoErr(e)
}

// Listmount is a wrapper for listmount(2). It fills mntIDs with the IDs of
// all mounts beneath the mount specified by req.Id (that is, its whole
// subtree, not only its direct children; use LSMT_ROOT to list the whole
// mount namespace), in mount ID order, and returns the number of IDs filled.
// Only mounts with IDs greater than req.Param (or less than it if
// LISTMOUNT_REVERSE is set in flags) are listed; use 0 to start from the
// beginning. If req.Size is 0, it is set to SizeofMntIdReq.
// https://man7.org/linux/man-pages/man2/listmount.2.html
//
// Requires kernel >= 6.8.
func Listmount(req *MntIdReq, mntIDs []uint64, flags uint) (n int, err error) {
	if req.Size == 0 {
		req.Size = SizeofMntIdReq
	}
	return listmount(req, mntIDs, flags)
}

// Statmount_t is the information about a mount returned by [Statmount].
// Only the fields selected by the Mask are valid.
type Statmount_t struct {
	Mask              uint64
	Sb_dev_major      uint32
	Sb_dev_minor      uint32
	Sb_magic          uint64
	Sb_flags          uint32
	Fs_type           string
	Mnt_id            uint64
	Mnt_parent_id     uint64
	Mnt_id_old        uint32
	Mnt_parent_id_old uint32
	Mnt_attr          uint64
	Mnt_propagation   uint64
	Mnt_peer_group    uint64
	Mnt_master        uint64
	Propagate_from    uint64
	Mnt_root          string
	Mnt_point         string
	Mnt_ns_id         uint64
	Mnt_opts          string
	Fs_subtype        string
	Sb_source         string
	Opt_array         []string
	Opt_sec_array     []string
	Supported_mask    uint64
	Mnt_uidmap        []string
	Mnt_gidmap        []string
}

// Statmount is a wrapper for statmount(2). It returns information about the
// mount specified by req.Id; req.Param is the mask of STATMOUNT_* flags
// selecting what information to return. If req.Size is 0, it is set to
// SizeofMntIdReq.
// https://man7.org/linux/man-pages/man2/statmount.2.html
//
// Requires kernel >= 6.8.
func Statmount(req *MntIdReq, flags uint) (*Statmount_t, error) {
	if req.Size == 0 {
		req.Size = SizeofMntIdReq
	}
	buf := make([]byte, 4096)
	for {
		err := statmount(req, buf, flags)
		if err == nil {
			break
		}
		if !errors.Is(err, unix.EOVERFLOW) {
			return nil, err
		}
		buf = make([]byte, 2*len(buf))
	}
	// buf may not be suitably aligned, so copy the data.
	var raw rawStatmount
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&raw)), sizeofRawStatmount), buf)
	if size := int(raw.Size); size < len(buf) {
		buf = buf[:size]
	}
	strs := buf[sizeofRawStatmount:]

	st := &Statmount_t{
		Mask:              raw.Mask,
		Sb_dev_major:      raw.Sb_dev_major,
		Sb_dev_minor:      raw.Sb_dev_minor,
		Sb_magic:          raw.Sb_magic,
		Sb_flags:          raw.Sb_flags,
		Mnt_id:            raw.Mnt_id,
		Mnt_parent_id:     raw.Mnt_parent_id,
		Mnt_id_old:        raw.Mnt_id_old,
		Mnt_parent_id_old: raw.Mnt_parent_id_old,
		Mnt_attr:          raw.Mnt_attr,
		Mnt_propagation:   raw.Mnt_propagation,
		Mnt_peer_group:    raw.Mnt_peer_group,
		Mnt_master:        raw.Mnt_master,
		Propagate_from:    raw.Propagate_from,
		Mnt_ns_id:         raw.Mnt_ns_id,
		Supported_mask:    raw.Supported_mask,
	}
	str := func(bit uint64, off uint32) string {
		if st.Mask&bit == 0 {
			return ""
		}
		return statmountStrings(strs, off, 1)[0]
	}
	arr := func(bit uint64, off, num uint32) []string {
		if st.Mask&bit == 0 {
			return nil
		}
		return statmountStrings(strs, off, num)
	}
	st.Fs_type = str(STATMOUNT_FS_TYPE, raw.Fs_type)
	st.Mnt_root = str(STATMOUNT_MNT_ROOT, raw.Mnt_root)
	st.Mnt_point = str(STATMOUNT_MNT_POINT, raw.Mnt_point)
	st.Mnt_opts = str(STATMOUNT_MNT_OPTS, raw.Mnt_opts)
	st.Fs_subtype = str(STATMOUNT_FS_SUBTYPE, raw.Fs_subtype)
	st.Sb_source = str(STATMOUNT_SB_SOURCE, raw.Sb_source)
	st.Opt_array = arr(STATMOUNT_OPT_ARRAY, raw.Opt_array, raw.Opt_num)
	st.Opt_sec_array = arr(STATMOUNT_OPT_SEC_ARRAY, raw.Opt_sec_array, raw.Opt_sec_num)
	st.Mnt_uidmap = arr(STATMOUNT_MNT_UIDMAP, raw.Mnt_uidmap, raw.Mnt_uidmap_num)
	st.Mnt_gidmap = arr(STATMOUNT_MNT_GIDMAP, raw.Mnt_gidmap, raw.Mnt_gidmap_num)

	return st, nil
}

// statmountStrings returns num consecutive NUL-terminated strings
// starting at offset off in buf.
func statmountStrings(buf []byte, off, num uint32) []string {
	strs := make([]string, num)
	start := uint64(off)
	for i := range strs {
		if start >= uint64(len(buf)) {
			break
		}
		s := buf[start:]
		if n := bytes.IndexByte(s, 0); n >= 0 {
			s = s[:n]
		}
		strs[i] = string(s)
		start += uint64(len(s)) + 1
	}
	return strs
}
