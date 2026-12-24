/*
Copyright 2014 The Kubernetes Authors.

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

package config

import (
	"fmt"
	"io"

	"github.com/spf13/cobra"

	"k8s.io/client-go/tools/clientcmd"
	cmdutil "k8s.io/kubectl/pkg/cmd/util"
	"k8s.io/kubectl/pkg/util/i18n"
	"k8s.io/kubectl/pkg/util/templates"
)

// CurrentContextOptions holds the command-line options for 'config current-context' sub command
type CurrentContextOptions struct {
	ConfigAccess clientcmd.ConfigAccess
	Context      string
}

var (
	currentContextLong = templates.LongDesc(i18n.T(`
		Display the current-context. If --context is specified, display the named context
		without changing the current-context in the kubeconfig file.`))

	currentContextExample = templates.Examples(`
		# Display the current-context
		kubectl config current-context`)
)

// NewCmdConfigCurrentContext returns a Command instance for 'config current-context' sub command
func NewCmdConfigCurrentContext(out io.Writer, configAccess clientcmd.ConfigAccess) *cobra.Command {
	options := &CurrentContextOptions{ConfigAccess: configAccess}

	cmd := &cobra.Command{
		Use:     "current-context",
		Short:   i18n.T("Display the current-context"),
		Long:    currentContextLong,
		Example: currentContextExample,
		Run: func(cmd *cobra.Command, args []string) {
			if flag := cmd.Flag(clientcmd.FlagContext); flag != nil {
				options.Context = flag.Value.String()
			}
			cmdutil.CheckErr(RunCurrentContext(out, options))
		},
	}

	return cmd
}

// RunCurrentContext performs the execution of 'config current-context' sub command
func RunCurrentContext(out io.Writer, options *CurrentContextOptions) error {
	config, err := options.ConfigAccess.GetStartingConfig()
	if err != nil {
		return err
	}

	contextName := config.CurrentContext
	if options.Context != "" {
		if _, exists := config.Contexts[options.Context]; !exists {
			return fmt.Errorf("cannot locate context %s", options.Context)
		}
		contextName = options.Context
	}
	if contextName == "" {
		return fmt.Errorf("current-context is not set")
	}

	_, err = fmt.Fprintf(out, "%s\n", contextName)
	return err
}
