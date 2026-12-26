/*
Copyright 2026 The Kubernetes Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package cmd

import (
	"crypto/x509"
	"encoding/pem"
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"k8s.io/cli-runtime/pkg/genericclioptions"
	"k8s.io/cli-runtime/pkg/printers"
	"k8s.io/client-go/rest"
)

func addClientCertificateWarning(flags *genericclioptions.ConfigFlags, errOut io.Writer) {
	if errOut == nil {
		return
	}
	previousWrap := flags.WrapConfigFn
	var warnOnce sync.Once
	printer := printers.NewWarningPrinter(errOut, printers.WarningPrinterOptions{Color: printers.AllowsColorOutput(errOut)})
	flags.WithWrapConfigFn(func(config *rest.Config) *rest.Config {
		if previousWrap != nil {
			config = previousWrap(config)
		}
		if warning := clientCertificateWarning(config, time.Now()); warning != "" {
			warnOnce.Do(func() { printer.Print(warning) })
		}
		return config
	})
}

// clientCertificateWarning checks only the configured static client leaf certificate.
// The transport still owns authentication and reports any load or parse error.
func clientCertificateWarning(config *rest.Config, now time.Time) string {
	if config == nil {
		return ""
	}
	data := config.CertData
	if len(data) == 0 && config.CertFile != "" {
		var err error
		data, err = readClientCertificateFile(config.CertFile, openClientCertificateFile)
		if err != nil {
			return ""
		}
	}
	// Like tls.X509KeyPair, use the first CERTIFICATE block, including
	// blocks with PEM headers, and parse only the leaf.
	var block *pem.Block
	for {
		block, data = pem.Decode(data)
		if block == nil {
			return ""
		}
		if block.Type == "CERTIFICATE" {
			break
		}
	}
	leaf, err := x509.ParseCertificate(block.Bytes)
	if err != nil {
		return ""
	}
	if now.Before(leaf.NotBefore) {
		return fmt.Sprintf("The configured client certificate is not valid until %s", leaf.NotBefore.UTC().Format(time.RFC3339))
	}
	if now.After(leaf.NotAfter) {
		return fmt.Sprintf("The configured client certificate expired at %s", leaf.NotAfter.UTC().Format(time.RFC3339))
	}
	return ""
}

func readClientCertificateFile(path string, openFile func(string) (*os.File, error)) ([]byte, error) {
	// Do not open known certificate streams before the transport reads them.
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return nil, err
	}
	file, err := openFile(path)
	if err != nil || file == nil {
		return nil, err
	}
	defer file.Close()
	// The path may have changed since Stat. Only read a regular opened file.
	info, err = file.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return nil, err
	}
	return io.ReadAll(file)
}
