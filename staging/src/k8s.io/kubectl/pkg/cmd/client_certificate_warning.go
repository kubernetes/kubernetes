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
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"k8s.io/cli-runtime/pkg/genericclioptions"
	"k8s.io/cli-runtime/pkg/printers"
	"k8s.io/client-go/rest"
	certutil "k8s.io/client-go/util/cert"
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
		data, err = os.ReadFile(config.CertFile)
		if err != nil {
			return ""
		}
	}
	if len(data) == 0 {
		return ""
	}
	certs, err := certutil.ParseCertsPEM(data)
	if err != nil {
		return ""
	}
	leaf := certs[0]
	if now.Before(leaf.NotBefore) {
		return fmt.Sprintf("The configured client certificate is not valid until %s", leaf.NotBefore.UTC().Format(time.RFC3339))
	}
	if now.After(leaf.NotAfter) {
		return fmt.Sprintf("The configured client certificate expired at %s", leaf.NotAfter.UTC().Format(time.RFC3339))
	}
	return ""
}
