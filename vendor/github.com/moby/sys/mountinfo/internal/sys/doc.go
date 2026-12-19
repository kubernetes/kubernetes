// Package sys provides wrappers for listmount(2) and statmount(2) Linux
// system calls, with the same API as proposed for golang.org/x/sys/unix
// (see https://go-review.googlesource.com/c/sys/+/863921).
//
// TODO: remove once these are available in golang.org/x/sys/unix
// (replacing sys.X with unix.X in the users).
package sys
