/*
Copyright The Kubernetes Authors.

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

package kuberc

import (
	"fmt"
	"os"
	"strings"

	"github.com/spf13/cobra"

	"k8s.io/cli-runtime/pkg/genericclioptions"
	"k8s.io/cli-runtime/pkg/genericiooptions"
	cmdutil "k8s.io/kubectl/pkg/cmd/util"
	v1 "k8s.io/kubectl/pkg/config/v1"
	"k8s.io/kubectl/pkg/kuberc"
	"k8s.io/kubectl/pkg/util/i18n"
	"k8s.io/kubectl/pkg/util/templates"
)

var (
	viewLong = templates.LongDesc(i18n.T(`Display the contents of the kuberc file in the specified output format.`))

	viewExample = templates.Examples(i18n.T(`
		# View kuberc configuration in YAML format (default)
		kubectl kuberc view

		# View kuberc configuration in JSON format
		kubectl kuberc view --output json

		# View a specific kuberc file
		kubectl kuberc view --kuberc /path/to/kuberc`))
)

// ViewOptions contains the options for viewing kuberc configuration
type ViewOptions struct {
	KubeRCFile string
	Explicit   bool
	PrintFlags *genericclioptions.PrintFlags

	preferences kuberc.PreferencesHandler

	genericiooptions.IOStreams
}

// NewCmdKubeRCView returns a Command instance for 'kuberc view' sub command
func NewCmdKubeRCView(streams genericiooptions.IOStreams) *cobra.Command {
	o := &ViewOptions{
		PrintFlags:  genericclioptions.NewPrintFlags("").WithDefaultOutput("yaml"),
		IOStreams:   streams,
		preferences: kuberc.NewPreferences(),
	}

	cmd := &cobra.Command{
		Use:                   "view",
		DisableFlagsInUseLine: true,
		Short:                 i18n.T("Display the current kuberc configuration"),
		Long:                  viewLong,
		Example:               viewExample,
		Run: func(cmd *cobra.Command, args []string) {
			cmdutil.CheckErr(o.Complete(cmd))
			cmdutil.CheckErr(o.Validate())
			cmdutil.CheckErr(o.Run())
		},
	}

	o.preferences.AddFlags(cmd.Flags())
	o.PrintFlags.AddFlags(cmd)

	return cmd
}

// Complete sets default values for ViewOptions
func (o *ViewOptions) Complete(cmd *cobra.Command) error {
	if cmd.Flags().Changed("kuberc") {
		o.KubeRCFile = cmd.Flag("kuberc").Value.String()
	}

	kubeRCFile, explicit, err := kuberc.LoadKuberc(o.KubeRCFile)
	if err != nil {
		return err
	}

	o.Explicit = explicit
	o.KubeRCFile = kubeRCFile
	return nil
}

// Validate validates the ViewOptions
func (o *ViewOptions) Validate() error {
	if o.KubeRCFile == "" {
		return fmt.Errorf("KUBERC is disabled via KUBERC=off environment variable")
	}

	return nil
}

// Run executes the view command
func (o *ViewOptions) Run() error {
	pref, err := kuberc.LoadPreference(o.KubeRCFile)
	if err != nil {
		if !os.IsNotExist(err) {
			return fmt.Errorf("error reading kuberc file: %w", err)
		}
		if o.Explicit {
			return fmt.Errorf("kuberc file not found at %s", o.KubeRCFile)
		}
		fmt.Fprintf(o.Out, "kuberc file not found at %s\n", o.KubeRCFile)                                        //nolint:errcheck
		fmt.Fprintf(o.Out, "Would you like to generate a default kuberc file with recommended options? (y/N): ") //nolint:errcheck
		var input string
		_, err := fmt.Fscanln(o.In, &input)
		if err != nil {
			return nil
		}

		if !strings.EqualFold(input, "y") {
			// The user declined to generate a default kuberc file,
			// so there is nothing to print.
			return nil
		}

		pref = kuberc.CreateDefaultPreference()
		fmt.Fprintf(o.Out, "\nSkipped adding credentialPluginPolicy: DenyAll.\n")                                               //nolint:errcheck
		fmt.Fprintf(o.Out, "See https://kubernetes.io/docs/reference/kubectl/kuberc/#suggested-defaults for more details.\n\n") //nolint:errcheck
		if err := kuberc.SavePreference(pref, o.KubeRCFile, o.Out); err != nil {
			return err
		}

	}

	if pref.Aliases == nil {
		pref.Aliases = []v1.AliasOverride{}
	}
	if pref.Defaults == nil {
		pref.Defaults = []v1.CommandDefaults{}
	}

	printer, err := o.PrintFlags.ToPrinter()
	if err != nil {
		return err
	}

	return printer.PrintObj(pref, o.Out)
}
